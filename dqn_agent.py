import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

class ReplayBuffer:
    """經驗回放池 (Experience Replay Buffer)"""
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class NaiveDQNNetwork(nn.Module):
    """基礎對照組：Naive DQN 神經網路架構"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.fc(x)


class DuelingDQNNetwork(nn.Module):
    """進階實驗組：Dueling DQN 神經網路架構"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # 共享特徵提取層
        self.feature_layer = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU()
        )
        
        # 狀態價值流 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 動作優勢流 A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # 結合 V(s) 與 A(s, a) 輸出最終 Q(s, a)
        # Q(s, a) = V(s) + (A(s, a) - mean(A(s, a)))
        qvals = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return qvals


class DQNAgent:
    """DQN 強化學習代理人控制器"""
    def __init__(
        self,
        state_dim=20,
        action_dim=5,
        mode="dueling",
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_freq=100,
        buffer_capacity=10000,
        max_vnfs=6,
        device=None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mode = mode
        self.max_vnfs = float(max_vnfs)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.steps_done = 0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # 建立網路
        if self.mode == "dueling":
            self.policy_net = DuelingDQNNetwork(state_dim, action_dim).to(self.device)
            self.target_net = DuelingDQNNetwork(state_dim, action_dim).to(self.device)
        else:
            self.policy_net = NaiveDQNNetwork(state_dim, action_dim).to(self.device)
            self.target_net = NaiveDQNNetwork(state_dim, action_dim).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state, is_training=True):
        """依據 epsilon-greedy 策略選擇動作"""
        if is_training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        with torch.no_grad():
            # 環境層已完成全端特徵預先縮放 (Model-ready 20維正規化向量)
            # 達成完美的模組化解耦，直接轉為 Tensor 送入神經網路推論
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()

    def push_memory(self, state, action, reward, next_state, done):
        """直接儲存預先正規化就緒的狀態向量進入 ReplayBuffer"""
        self.memory.push(state, action, reward, next_state, done)

    def update(self):
        """從 Buffer 取樣並更新神經網路權重"""
        if len(self.memory) < self.batch_size:
            return None

        state_batch, action_batch, reward_batch, next_state_batch, done_batch = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(state_batch).to(self.device)
        actions = torch.LongTensor(action_batch).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(reward_batch).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_state_batch).to(self.device)
        dones = torch.FloatTensor(done_batch).unsqueeze(1).to(self.device)

        # 計算當前狀態動作的 Q(s, a)
        q_values = self.policy_net(states).gather(1, actions)

        # 計算目標 Q 值
        with torch.no_grad():
            max_next_q_values = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q_values = rewards + (self.gamma * max_next_q_values * (1 - dones))

        # 計算 Loss 並反向傳播
        loss = self.loss_fn(q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        # 加入梯度裁剪防爆發
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # 同步 Target 網路
        self.steps_done += 1
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # 衰減探索率 epsilon
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def save_model(self, filepath):
        torch.save(self.policy_net.state_dict(), filepath)

    def load_model(self, filepath):
        self.policy_net.load_state_dict(torch.load(filepath, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.policy_net.eval()
        self.target_net.eval()
