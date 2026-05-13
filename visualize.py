import os
import argparse
import time
import pygame
import numpy as np
from sfc_env import SFCDeploymentEnv
from dqn_agent import DQNAgent

def run_visualization(mode="dueling", episodes=5, max_cpu=100.0):
    model_path = os.path.join("results", f"{mode}_dqn.pth")
    use_random = False

    print(f"\n{'='*50}")
    print(f"🎬 SFC 輕量化部署動態視覺化展示")
    print(f"{'='*50}")

    agent = DQNAgent(state_dim=20, action_dim=5, mode=mode)

    if os.path.exists(model_path):
        print(f"載入訓練權重: {model_path}")
        agent.load_model(model_path)
    else:
        print(f"⚠️ 找不到權重檔案 [{model_path}]！")
        print("將自動切換為【隨機策略 (Random Demo)】以展示介面效果。建議先執行 python train.py 完成訓練。")
        use_random = True

    env = SFCDeploymentEnv(render_mode="human", max_cpu=max_cpu)

    for ep in range(episodes):
        obs, info = env.reset()
        print(f"\n--- [Episode {ep+1}/{episodes}] 開始部署新請求 ---")
        print(f"VNF 需求序列: {[round(x, 1) for x in info['vnf_demands']]}")
        
        # 動畫開始前稍微停留，讓觀賞者看清初始狀態
        pygame.time.delay(1000)
        
        step = 0
        while True:
            step += 1
            if use_random:
                # 隨機選擇動作示範
                action = env.action_space.sample()
            else:
                # 依據訓練好的 Policy 進行貪婪推論
                action = agent.select_action(obs, is_training=False)

            print(f"Step {step}: AI 決定將當前 VNF 放置於【伺服器節點 {action}】")
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 短暫停留讓高亮回饋與數值扣減清晰呈現
            pygame.time.delay(800)

            if terminated:
                status = info.get("status", "")
                msg = info.get("message", "")
                if status == "Success":
                    print(f"🎉 部署結果: 成功！ (+5分) | {msg}")
                else:
                    print(f"💥 部署結果: 失敗！ (-5分) | {msg}")
                break
                
        # 回合結束後停留，讓觀賞者檢視最終結果畫面
        print(f"--- [Episode {ep+1}] 結束 ---")
        pygame.time.delay(2000)

    # 在正常展示結束後，特地塞入一個「必定失敗 (Guaranteed Failure)」的極端測試範例
    print(f"\n{'='*50}")
    print("🚨 特別展示：載入極端惡劣狀態 (必定失敗範例)")
    print("將所有伺服器剩餘 CPU 強制設為極低 (5.0)，測試超載觸發與懲罰機制")
    print(f"{'='*50}")

    obs, info = env.reset()
    # 強制覆寫伺服器可用 CPU 為 5.0
    env.node_cpu = np.array([5.0] * env.num_nodes, dtype=np.float32)
    # 重新取得更新後的觀測狀態
    obs = env._get_obs()
    env.render()

    print(f"\n--- [特別測試回合] 開始部署 ---")
    print(f"當前所有伺服器 CPU 皆只剩 5.0，而 VNF 需求序列為: {[round(x, 1) for x in info['vnf_demands']]}")
    pygame.time.delay(1500)

    step = 0
    while True:
        step += 1
        if use_random:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, is_training=False)

        print(f"Step {step}: AI 嘗試將當前 VNF 放置於【伺服器節點 {action}】...")
        obs, reward, terminated, truncated, info = env.step(action)
        pygame.time.delay(1000)

        if terminated:
            status = info.get("status", "")
            msg = info.get("message", "")
            if status == "Success":
                print(f"🎉 部署結果: 成功！ (+5分) | {msg}")
            else:
                print(f"💥 觸發預期失敗！ (-5分) | {msg}")
            break

    print(f"--- [特別測試回合] 結束 ---")
    pygame.time.delay(3000)

    print("\n✨ 視覺化展示完畢，關閉視窗。")
    env.close()

def main():
    parser = argparse.ArgumentParser(description="動態渲染與展示 SFC 部署決策過程")
    parser.add_argument("--mode", type=str, default="dueling", choices=["naive", "dueling"],
                        help="選擇載入推論的模型模式: naive 或 dueling (預設載入成效最佳的 dueling)")
    parser.add_argument("--episodes", type=int, default=5, help="展示的回合數")
    args = parser.parse_args()

    run_visualization(mode=args.mode, episodes=args.episodes)

if __name__ == "__main__":
    main()
