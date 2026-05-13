import os
import argparse
import numpy as np
import torch
from sfc_env import SFCDeploymentEnv
from dqn_agent import DQNAgent

def train_agent(mode="dueling", episodes=800, max_cpu=100.0):
    print(f"\n{'='*50}")
    print(f"🚀 開始訓練 AI 代理人模式: [{mode.upper()} DQN]")
    print(f"{'='*50}")

    env = SFCDeploymentEnv(render_mode=None, max_cpu=max_cpu)
    agent = DQNAgent(
        state_dim=20,
        action_dim=5,
        mode=mode,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.994,
        batch_size=64,
        target_update_freq=80
    )

    rewards_history = []
    losses_history = []
    success_history = []

    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_losses = []
        is_success = 0.0

        while True:
            action = agent.select_action(obs, is_training=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            agent.push_memory(obs, action, reward, next_obs, terminated)
            loss = agent.update()
            
            if loss is not None:
                ep_losses.append(loss)
                
            ep_reward += reward
            obs = next_obs

            if terminated:
                if info.get("status") == "Success":
                    is_success = 1.0
                break

        rewards_history.append(ep_reward)
        avg_loss = np.mean(ep_losses) if ep_losses else 0.0
        losses_history.append(avg_loss)
        success_history.append(is_success)

        # 每 50 回合輸出一次進度報告
        if (ep + 1) % 50 == 0:
            recent_rewards = rewards_history[-50:]
            recent_success = success_history[-50:]
            print(f"Episode {ep+1:4d}/{episodes} | "
                  f"Avg Reward (last 50): {np.mean(recent_rewards):.2f} | "
                  f"Success Rate (last 50): {np.mean(recent_success)*100:.1f}% | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Avg Loss: {avg_loss:.4f}")

    # 確保儲存目錄存在
    os.makedirs("results", exist_ok=True)
    
    # 儲存權重與訓練紀錄數據
    model_path = os.path.join("results", f"{mode}_dqn.pth")
    agent.save_model(model_path)
    print(f"✅ 模型權重已成功儲存至: {model_path}")

    np.save(os.path.join("results", f"{mode}_rewards.npy"), np.array(rewards_history))
    np.save(os.path.join("results", f"{mode}_losses.npy"), np.array(losses_history))
    np.save(os.path.join("results", f"{mode}_success.npy"), np.array(success_history))
    print(f"📊 訓練指標數據已儲存至 results/ 目錄下。")

def main():
    parser = argparse.ArgumentParser(description="訓練 SFC 部署強化學習代理人")
    parser.add_argument("--mode", type=str, default="both", choices=["naive", "dueling", "both"],
                        help="選擇訓練模式: naive, dueling 或 both (預設連續訓練兩者以供對比)")
    parser.add_argument("--episodes", type=int, default=800, help="訓練回合數")
    args = parser.parse_args()

    if args.mode == "both":
        train_agent(mode="naive", episodes=args.episodes)
        train_agent(mode="dueling", episodes=args.episodes)
    else:
        train_agent(mode=args.mode, episodes=args.episodes)

if __name__ == "__main__":
    main()
