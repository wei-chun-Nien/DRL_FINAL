import os
import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window_size=50):
    """計算移動平均以平滑曲線"""
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def plot_learning_curve(naive_rewards, dueling_rewards, save_dir="results"):
    plt.figure(figsize=(10, 6), dpi=150)
    
    # 繪製原始數據的淺色背景
    plt.plot(naive_rewards, alpha=0.2, color='#E74C3C', label='Naive DQN (Raw)')
    plt.plot(dueling_rewards, alpha=0.2, color='#2ECC71', label='Dueling DQN (Raw)')

    # 繪製平滑曲線
    naive_smoothed = moving_average(naive_rewards, window_size=50)
    dueling_smoothed = moving_average(dueling_rewards, window_size=50)
    
    # 調整 x 軸對齊
    x_naive = np.arange(len(naive_smoothed)) + 49
    x_dueling = np.arange(len(dueling_smoothed)) + 49

    plt.plot(x_naive, naive_smoothed, color='#C0392B', linewidth=2.5, label='Naive DQN (MA-50)')
    plt.plot(x_dueling, dueling_smoothed, color='#27AE60', linewidth=2.5, label='Dueling DQN (MA-50)')

    plt.title('Learning Curve Comparison (Episode vs Total Reward)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Total Reward', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none', shadow=True)
    plt.tight_layout()
    
    out_path = os.path.join(save_dir, 'learning_curve.png')
    plt.savefig(out_path)
    plt.close()
    print(f"📈 成功匯出收斂曲線圖至: {out_path}")

def plot_loss_curve(naive_losses, dueling_losses, save_dir="results"):
    plt.figure(figsize=(10, 6), dpi=150)
    
    # 由於初期的 loss 可能非常大，我們取對數或繪製後期的趨勢
    # 為了清晰展示，加上平滑
    naive_smoothed = moving_average(naive_losses, window_size=20)
    dueling_smoothed = moving_average(dueling_losses, window_size=20)
    
    plt.plot(naive_smoothed, color='#E67E22', linewidth=2, label='Naive DQN Loss (MA-20)')
    plt.plot(dueling_smoothed, color='#2980B9', linewidth=2, label='Dueling DQN Loss (MA-20)')

    plt.title('Training Loss Curve Comparison', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Training Steps / Episodes', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.yscale('log') # 使用對數刻度呈現更清晰的下降趨勢
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', shadow=True)
    plt.tight_layout()
    
    out_path = os.path.join(save_dir, 'loss_curve.png')
    plt.savefig(out_path)
    plt.close()
    print(f"📉 成功匯出 Loss 曲線圖至: {out_path}")

def plot_success_rate(naive_success, dueling_success, save_dir="results", last_n=100):
    # 計算最後 N 個回合的成功率
    naive_rate = np.mean(naive_success[-last_n:]) * 100 if len(naive_success) >= last_n else np.mean(naive_success) * 100
    dueling_rate = np.mean(dueling_success[-last_n:]) * 100 if len(dueling_success) >= last_n else np.mean(dueling_success) * 100

    plt.figure(figsize=(7, 6), dpi=150)
    models = ['Naive DQN', 'Dueling DQN']
    rates = [naive_rate, dueling_rate]
    colors = ['#E74C3C', '#2ECC71']
    
    bars = plt.bar(models, rates, color=colors, width=0.5, edgecolor='black', linewidth=1.2, alpha=0.85)
    
    # 在柱狀圖上方加上數值標籤
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.title(f'Success Rate Comparison (Last {last_n} Episodes)', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Deployment Success Rate (%)', fontsize=12)
    plt.ylim(0, 115) # 留出頂部標籤空間
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    # 美化邊框
    for spine in ['top', 'right']:
        plt.gca().spines[spine].set_visible(False)
        
    plt.tight_layout()
    
    out_path = os.path.join(save_dir, 'success_rate_comparison.png')
    plt.savefig(out_path)
    plt.close()
    print(f"📊 成功匯出成功率比較圖至: {out_path}")

def main():
    save_dir = "results"
    naive_rew_file = os.path.join(save_dir, "naive_rewards.npy")
    dueling_rew_file = os.path.join(save_dir, "dueling_rewards.npy")
    naive_loss_file = os.path.join(save_dir, "naive_losses.npy")
    dueling_loss_file = os.path.join(save_dir, "dueling_losses.npy")
    naive_succ_file = os.path.join(save_dir, "naive_success.npy")
    dueling_succ_file = os.path.join(save_dir, "dueling_success.npy")

    # 檢查檔案是否存在
    required_files = [naive_rew_file, dueling_rew_file, naive_loss_file, dueling_loss_file, naive_succ_file, dueling_succ_file]
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print(f"⚠️ 找不到訓練紀錄數據檔案: {missing}")
        print("請先執行 python train.py 產生對比訓練數據！")
        return

    # 載入數據
    naive_rewards = np.load(naive_rew_file)
    dueling_rewards = np.load(dueling_rew_file)
    naive_losses = np.load(naive_loss_file)
    dueling_losses = np.load(dueling_loss_file)
    naive_success = np.load(naive_succ_file)
    dueling_success = np.load(dueling_succ_file)

    print(f"\n{'='*50}")
    print("📊 實驗數據評估與圖表產出開始")
    print(f"{'='*50}")

    plot_learning_curve(naive_rewards, dueling_rewards, save_dir)
    plot_loss_curve(naive_losses, dueling_losses, save_dir)
    plot_success_rate(naive_success, dueling_success, save_dir, last_n=100)

    print(f"\n✨ 所有實驗評估圖表已順利匯出完成！")

if __name__ == "__main__":
    main()
