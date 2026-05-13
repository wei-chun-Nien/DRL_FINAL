import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import sys

class SFCDeploymentEnv(gym.Env):
    """
    基於 Gymnasium 標準的服務功能鏈 (SFC) 深度強化學習部署模擬器。
    包含 5 個伺服器節點，具備動態隨機 VNF 鏈長度 (3~6)、初始資源緊缺搶佔、
    完備 20 維預設正規化觀測狀態，以及多目標複合獎勵引導機制。
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 2}

    def __init__(self, render_mode=None, max_cpu=100.0, num_nodes=5, min_vnfs=3, max_vnfs=6):
        super().__init__()
        self.num_nodes = num_nodes
        self.min_vnfs = min_vnfs
        self.max_vnfs = max_vnfs
        self.current_num_vnfs = min_vnfs
        self.max_cpu = max_cpu
        self.render_mode = render_mode

        # 動作空間：選擇將當前 VNF 放置於哪一個伺服器節點 (0 ~ 4)
        self.action_space = spaces.Discrete(self.num_nodes)

        # 狀態空間深度重構：20 維正規化完備特徵向量
        # 全維度預先縮放至 0.0 ~ 1.0 範圍
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(20,), dtype=np.float32)

        # 環境內部狀態
        self.node_cpu = np.zeros(self.num_nodes, dtype=np.float32)
        self.vnf_demands = np.zeros(self.max_vnfs, dtype=np.float32)
        self.current_vnf_index = 0
        self.last_action = None

        # Pygame 渲染相關屬性
        self.window = None
        self.clock = None
        self.window_size = (1000, 500)
        
        # 顏色定義 (高質感深色調與活力亮色)
        self.COLOR_BG = (18, 20, 28)          # 深色背景
        self.COLOR_CARD = (30, 34, 48)        # 卡片背景
        self.COLOR_CARD_BORDER = (45, 51, 71) # 卡片邊框
        self.COLOR_HIGHLIGHT = (0, 212, 255)  # 決策高亮邊框 (亮藍綠色)
        self.COLOR_TEXT_MAIN = (240, 242, 245)# 主要文字
        self.COLOR_TEXT_SUB = (150, 155, 170) # 次要文字
        self.COLOR_GREEN = (46, 204, 113)     # 資源充足
        self.COLOR_YELLOW = (241, 196, 15)    # 資源中等
        self.COLOR_RED = (231, 76, 60)        # 資源緊缺

    def _get_obs(self):
        """
        組裝 20 維度模型就緒 (Model-ready) 完備特徵向量：
        1. normalized_node_cpu (5): node_cpu / max_cpu
        2. current_demand (1): demand / 30.0
        3. remaining_steps (1): 剩餘 VNF 數量比例
        4. vnf_sequence_padded (6): 全鏈需求序列 Padding
        5. [mean_cpu, std_cpu] (2): 剩餘 CPU 比例的均值與標準差
        6. can_place_mask (5): 合法動作遮罩 (1.0為可放置, 0.0為不可)
        """
        # 1. 伺服器剩餘 CPU 正規化比例
        norm_cpu = self.node_cpu / self.max_cpu
        
        # 2. 當前 VNF 需求數值正規化
        curr_demand = 0.0
        if self.current_vnf_index < self.current_num_vnfs:
            curr_demand = self.vnf_demands[self.current_vnf_index] / 30.0
            
        # 3. 剩餘步數比例
        rem_steps = float(self.current_num_vnfs - self.current_vnf_index) / float(self.max_vnfs)
        
        # 4. 全鏈需求 Padding 序列
        padded_seq = np.zeros(self.max_vnfs, dtype=np.float32)
        padded_seq[:self.current_num_vnfs] = self.vnf_demands[:self.current_num_vnfs] / 30.0
        
        # 5. 分布統計特徵
        mean_cpu = np.mean(norm_cpu)
        std_cpu = np.std(norm_cpu)
        
        # 6. 合法放置遮罩
        can_place = np.zeros(self.num_nodes, dtype=np.float32)
        if self.current_vnf_index < self.current_num_vnfs:
            raw_demand = self.vnf_demands[self.current_vnf_index]
            can_place = (self.node_cpu >= raw_demand).astype(np.float32)
            
        # 組合全部特徵 (共 5 + 1 + 1 + 6 + 2 + 5 = 20 維)
        obs = np.concatenate([
            norm_cpu,
            [curr_demand],
            [rem_steps],
            padded_seq,
            [mean_cpu, std_cpu],
            can_place
        ]).astype(np.float32)
        
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 動態決定當次請求的 VNF 總數量介於 [min_vnfs, max_vnfs]
        self.current_num_vnfs = int(self.np_random.integers(self.min_vnfs, self.max_vnfs + 1))
        
        # 伺服器容量限制與資源競爭 (Resource Contention)
        # 模擬各節點帶有隨機背景負載，使初始可用 CPU 落在 [40.0, 90.0] 之間
        self.node_cpu = self.np_random.uniform(40.0, 90.0, size=self.num_nodes).astype(np.float32)
        
        # 隨機產生 VNF 的 CPU 需求，範圍為 [10, 20, 30]
        possible_demands = [10.0, 20.0, 30.0]
        self.vnf_demands = self.np_random.choice(possible_demands, size=self.current_num_vnfs).astype(np.float32)
        
        self.current_vnf_index = 0
        self.last_action = None

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {"status": "Reset", "vnf_demands": self.vnf_demands.tolist()}

    def step(self, action):
        err_msg = f"{action!r} ({type(action)}) invalid"
        assert self.action_space.contains(action), err_msg

        self.last_action = action
        current_demand = self.vnf_demands[self.current_vnf_index]
        
        terminated = False
        truncated = False
        reward = 0.0
        info = {}

        # 檢查目標節點剩餘 CPU 是否足夠放置當前的 VNF
        base_reward = 0.0
        if self.node_cpu[action] >= current_demand:
            self.node_cpu[action] -= current_demand
            self.current_vnf_index += 1
            
            if self.current_vnf_index >= self.current_num_vnfs:
                base_reward = 5.0
                terminated = True
                info = {"status": "Success", "message": f"成功部署整條 SFC (長度: {self.current_num_vnfs})！"}
            else:
                base_reward = 0.0
                info = {"status": "Deploying", "message": f"成功部署 VNF {self.current_vnf_index-1} 於節點 {action}"}
        else:
            base_reward = -5.0
            terminated = True
            info = {"status": "Failure", "message": f"節點 {action} 資源不足 (需求: {current_demand}, 剩餘: {self.node_cpu[action]:.1f})，發生超載！"}

        # 複合多目標獎勵運算 (Multi-objective Reward)
        # 1. 起始/終局 Base Reward
        reward = base_reward
        
        # 2. Step 消耗代價
        reward -= 0.05
        
        # 3. 碎片化懲罰 (Fragmentation Penalty)
        # 剩餘 CPU 小於最小需求(10.0)但大於0的節點數
        frag_count = np.sum((self.node_cpu < 10.0) & (self.node_cpu > 0.0))
        reward -= 0.1 * float(frag_count)
        
        # 4. 負載平衡激勵 (Load Balance Score)
        # 分布越均勻，標準差越小，得分越高
        norm_cpu_ratios = self.node_cpu / self.max_cpu
        std_ratio = np.std(norm_cpu_ratios)
        lb_score = 1.0 - float(std_ratio)
        reward += 0.5 * lb_score

        if self.render_mode == "human":
            self.render()
            # 若是在觀看動畫，動作後短暫暫停讓視覺回饋更明顯
            pygame.time.delay(600)

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return

        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.set_caption("SFC 輕量化部署即時監控系統 (DRL Agent Visualizer)")
            self.window = pygame.display.set_mode(self.window_size)
            self.clock = pygame.time.Clock()

        # 處理 Pygame 視窗事件以防卡死
        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

        # 建立畫布
        surface = pygame.Surface(self.window_size)
        surface.fill(self.COLOR_BG)

        # 啟用反鋸齒字體支援中文 (優先使用微軟正黑體)
        zh_fonts = "microsoftjhenghei, simhei, mingliu, segoeui, arial"
        font_title = pygame.font.SysFont(zh_fonts, 28, bold=True)
        font_subtitle = pygame.font.SysFont(zh_fonts, 20)
        font_node = pygame.font.SysFont(zh_fonts, 18, bold=True)
        font_cpu = pygame.font.SysFont(zh_fonts, 16)

        # 1. 繪製頂部進度追蹤與資訊列
        title_text = "SFC 輕量化部署模擬器"
        if self.current_vnf_index < self.current_num_vnfs:
            progress_text = f"進度追蹤: 正在部署第 {self.current_vnf_index + 1} / {self.current_num_vnfs} 個 VNF"
            demand_text = f"當前 VNF CPU 需求: {self.vnf_demands[self.current_vnf_index]:.1f}"
        else:
            progress_text = "進度追蹤: 部署完畢！"
            demand_text = "當前 VNF CPU 需求: 無"

        img_title = font_title.render(title_text, True, self.COLOR_TEXT_MAIN)
        img_progress = font_subtitle.render(progress_text, True, self.COLOR_HIGHLIGHT)
        img_demand = font_subtitle.render(demand_text, True, self.COLOR_YELLOW)

        surface.blit(img_title, (40, 25))
        surface.blit(img_progress, (40, 70))
        surface.blit(img_demand, (40, 100))

        # 繪製分隔線
        pygame.draw.line(surface, self.COLOR_CARD_BORDER, (40, 140), (self.window_size[0] - 40, 140), 2)

        # 2. 繪製 5 個伺服器節點的精美卡片與資源監控圓圈
        card_width = 150
        card_height = 240
        spacing = 35
        start_x = 50
        start_y = 180

        for i in range(self.num_nodes):
            x = start_x + i * (card_width + spacing)
            y = start_y
            
            # 卡片基本框
            card_rect = pygame.Rect(x, y, card_width, card_height)
            
            # 判斷是否為被選中的高亮節點
            if self.last_action == i:
                # 繪製發光高亮外框
                glow_rect = pygame.Rect(x-4, y-4, card_width+8, card_height+8)
                pygame.draw.rect(surface, self.COLOR_HIGHLIGHT, glow_rect, border_radius=12)
                pygame.draw.rect(surface, self.COLOR_CARD, card_rect, border_radius=10)
            else:
                pygame.draw.rect(surface, self.COLOR_CARD, card_rect, border_radius=10)
                pygame.draw.rect(surface, self.COLOR_CARD_BORDER, card_rect, width=2, border_radius=10)

            # 節點標題文字
            node_label = font_node.render(f"Server Node {i}", True, self.COLOR_TEXT_MAIN)
            surface.blit(node_label, (x + (card_width - node_label.get_width()) // 2, y + 15))

            # 剩餘 CPU 比例與圓圈顏色決定
            remaining_cpu = self.node_cpu[i]
            cpu_ratio = remaining_cpu / self.max_cpu
            
            if cpu_ratio > 0.6:
                circle_color = self.COLOR_GREEN
            elif cpu_ratio > 0.3:
                circle_color = self.COLOR_YELLOW
            else:
                circle_color = self.COLOR_RED

            # 圓圈中心與半徑
            center_x = x + card_width // 2
            center_y = y + 110
            outer_radius = 45
            inner_radius = 38

            # 繪製外環底色
            pygame.draw.circle(surface, self.COLOR_BG, (center_x, center_y), outer_radius)
            # 動態顯示剩餘 CPU 的色彩填充 (以實心圓圈顏色代表當前健康度)
            pygame.draw.circle(surface, circle_color, (center_x, center_y), int(inner_radius * max(cpu_ratio, 0.05)))
            # 畫一個精緻外框
            pygame.draw.circle(surface, circle_color, (center_x, center_y), outer_radius, width=3)

            # 圓圈內/下方的數值文字
            cpu_val_str = f"{remaining_cpu:.1f}"
            img_cpu_val = font_node.render(cpu_val_str, True, self.COLOR_TEXT_MAIN)
            surface.blit(img_cpu_val, (center_x - img_cpu_val.get_width() // 2, center_y - img_cpu_val.get_height() // 2))

            # 卡片下方詳細資訊
            lbl_capacity = font_cpu.render(f"Cap: {self.max_cpu:.0f}", True, self.COLOR_TEXT_SUB)
            surface.blit(lbl_capacity, (x + (card_width - lbl_capacity.get_width()) // 2, y + 180))

            # 若該節點剛剛被放置了 VNF，額外繪製一個行動圖示標籤
            if self.last_action == i and self.current_vnf_index > 0:
                action_lbl = font_cpu.render("+ VNF Placed", True, self.COLOR_HIGHLIGHT)
                surface.blit(action_lbl, (x + (card_width - action_lbl.get_width()) // 2, y + 205))

        if self.render_mode == "human":
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        elif self.render_mode == "rgb_array":
            return np.transpose(np.array(pygame.surfarray.pixels3d(surface)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None

if __name__ == "__main__":
    # 簡單冒煙測試以確認環境可正常執行
    env = SFCDeploymentEnv(render_mode="human")
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Initial observation vector:\n{obs}")
    print("VNF Demands:", info["vnf_demands"])
    
    for step in range(3):
        # 隨機選擇動作測試
        action = env.action_space.sample()
        print(f"\nStep {step+1}: Agent chooses Node {action}")
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Observation vector:\n{obs}")
        print(f"Composite Reward: {reward:.3f}, Terminated: {terminated}, Info: {info}")
        if terminated:
            print("Episode ended.")
            break
            
    pygame.time.delay(1000)
    env.close()
