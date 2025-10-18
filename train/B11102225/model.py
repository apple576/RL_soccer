import os
import gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import soccer_twos
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========================
# Actor-Critic Network
# ========================
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        self.policy = nn.Linear(128, act_dim)
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        x = self.shared(x)
        return self.policy(x), self.value(x)

# ========================
# PPO Algorithm
# ========================
class PPOAgent:
    def __init__(self, obs_dim, act_dim, gamma=0.99, lr=3e-4, clip_eps=0.2):
        self.model = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_eps = clip_eps

    def select_action(self, obs, deterministic=False):
        obs = torch.tensor(obs, dtype=torch.float32).to(device)
        logits, _ = self.model(obs)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            action = torch.argmax(probs, dim=-1)  # 直接選擇機率最大
        else:
            action = dist.sample()  # 隨機取樣

        return action.item(), dist.log_prob(action)

    def compute_returns(self, rewards, dones, values, next_value):
        returns = []
        R = next_value
        for step in reversed(range(len(rewards))):
            R = rewards[step] + self.gamma * R * (1 - dones[step])
            returns.insert(0, R)
        return torch.tensor(returns, dtype=torch.float32).to(device)

    def train_step(self, obs, actions, log_probs_old, returns, values, update_epochs=4):
        obs = torch.tensor(obs, dtype=torch.float32).to(device)
        actions = torch.tensor(actions).to(device)
        log_probs_old = torch.tensor(log_probs_old, dtype=torch.float32).to(device)
        returns = returns.detach()
        values = torch.tensor(values, dtype=torch.float32).to(device)

        for _ in range(update_epochs):
            logits, new_values = self.model(obs)
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            log_probs_new = dist.log_prob(actions)

            ratios = torch.exp(log_probs_new - log_probs_old)
            advantages = returns - values
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.functional.mse_loss(new_values.squeeze(), returns)
            loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

# ========================
# Custom Reward Wrapper
# ========================
class RewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        reward_dense = 0
        penalty_dense = 0

        ### --- obs 前處理 ---
        obs_front = obs[:264].reshape(3, 11, 8)  # (t-2, t-1, t), 前方 11 條 ray
        obs_back = obs[264:].reshape(3, 3, 8)  # (t-2, t-1, t), 後方 3 條 ray

        obs_front_t0 = obs_front[0]
        obs_front_t1 = obs_front[1]
        obs_front_t2 = obs_front[2]  # 最新幀

        obs_back_t0 = obs_back[0]
        obs_back_t1 = obs_back[1]
        obs_back_t2 = obs_back[2]  # 最新幀

        # --- 提取當前幀的球與敵方球門資訊 ---
        front_ball_flags = obs_front_t2[:, 0]
        front_goal_flags = obs_front_t2[:, 2]
        front_distances = obs_front_t2[:, 7]

        back_ball_flags = obs_back_t2[:, 0]
        back_goal_flags = obs_back_t2[:, 2]
        back_distances = obs_back_t2[:, 7]

        # --- 判斷球和球門的位置 index ---
        if 1.0 in front_ball_flags and 1.0 in front_goal_flags:
            ball_idx = int(np.where(front_ball_flags == 1.0)[0][0])
            goal_idx = int(np.where(front_goal_flags == 1.0)[0][0])

            # 當前球與球門的距離（獎勵：距離越小越好）
            d_ball = front_distances[ball_idx]
            d_goal = front_distances[goal_idx]
            angle_deg = abs(ball_idx - goal_idx) * 12
            angle_rad = np.deg2rad(angle_deg)
            ball_to_goal = np.sqrt(d_ball**2 + d_goal**2 - 2 * d_ball * d_goal * np.cos(angle_rad))
            print("球球門距離",ball_to_goal)
            # --- 正向 shaping ---
            if ball_to_goal < 0.15:
                reward_dense += 10.0
            elif ball_to_goal < 0.3:
                reward_dense += 5.0
            elif ball_to_goal < 0.5:
                reward_dense += 2.5
            elif ball_to_goal < 0.7:
                reward_dense += 1.0
            else:
                penalty_dense += 2.0  # 離太遠，明確懲罰

            # 檢查是否往後傳（t-2 / t-1 任一比 t 靠近）

            for prev_obs in [obs_front_t0, obs_front_t1]:
                ball_flags_prev = prev_obs[:, 0]
                goal_flags_prev = prev_obs[:, 2]
                distances_prev = prev_obs[:, 7]

                if 1.0 in ball_flags_prev and 1.0 in goal_flags_prev:
                    ball_idx_prev = int(np.where(ball_flags_prev == 1.0)[0][0])
                    goal_idx_prev = int(np.where(goal_flags_prev == 1.0)[0][0])
                    d_ball_prev = distances_prev[ball_idx_prev]
                    d_goal_prev = distances_prev[goal_idx_prev]
                    angle_rad_prev = np.deg2rad(abs(ball_idx_prev - goal_idx_prev) * 12)
                    ball_to_goal_prev = np.sqrt(
                        d_ball_prev**2 + d_goal_prev**2 - 2 * d_ball_prev * d_goal_prev * np.cos(angle_rad_prev)
                    )

                    if ball_to_goal_prev < ball_to_goal:
                        penalty_dense += 5.0
                        break

        # --- 球在視野內與方向引導 ---
        if not (1.0 in front_ball_flags):
            penalty_dense += 0.5  # 正面沒看到球（方向錯誤）

        elif 1.0 in front_ball_flags:
            reward_dense += 0.2  # 微小獎勵：你有看到球
            ball_idx = int(np.where(front_ball_flags == 1.0)[0][0])
            d = front_distances[ball_idx]
            #print(d)
            if d > 0.3:  # 距離超過就扣分
                penalty_dense += 3.0
            else:
                reward_dense += 3.0
                #print("接近球了")

            reward_dense += 2.0 / (1 + front_distances[ball_idx])  #人離球越近越好

        if 1.0 in back_ball_flags:
            ball_idx = int(np.where(back_ball_flags == 1.0)[0][0])
            d = back_distances[ball_idx]
            penalty_dense += 0.5 + (1.0 / (1 + d))  # 離得越近，懲罰越強（你還不轉身？）

        # 若球在 t-1 在背後，現在在前方：鼓勵轉向成功
        if (1.0 in obs_back_t1[:, 0]) and (1.0 in front_ball_flags):
            reward_dense += 0.5

        # 上一幀球距離
        if 1.0 in front_ball_flags and 1.0 in obs_front_t1[:, 0]:
            idx_now = int(np.where(front_ball_flags == 1.0)[0][0])
            idx_prev = int(np.where(obs_front_t1[:, 0] == 1.0)[0][0])
            d_now = front_distances[idx_now]
            d_prev = obs_front_t1[:, 7][idx_prev]
    
            if d_now < d_prev:
                reward_dense += 3.0  # 更靠近球，給獎勵
            elif d_now > d_prev:
                penalty_dense += 2.0  # 離球遠了，扣分

        # --- 每步時間成本 ---
        penalty_dense += 0.01

        ### --- 總 reward ---
        total_reward = reward + reward_dense - penalty_dense
        return obs, total_reward, done, info


# ========================
# Training Loop
# ========================
def train():
    MODEL_PATH = "model/ppo_soccer_model.pt"
    env = soccer_twos.make(
        render=True,
        flatten_branched=True,
        variation=soccer_twos.EnvType.team_vs_policy,
        single_player=True,
        opponent_policy=lambda *_: 0
    )
    env = RewardWrapper(env)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    agent = PPOAgent(obs_dim, act_dim)

    # 嘗試載入已訓練的模型參數（如果存在的話）
    if os.path.exists(MODEL_PATH):
        print("載入先前模型參數中...")
        state_dict = torch.load(MODEL_PATH, map_location=device)  # 讀取權重
        agent.model.load_state_dict(state_dict)                   # 載入到 model 結構中
        agent.model.to(device)                                    # 確保在 GPU 上
        print("模型載入成功，將繼續訓練。")
    else:
        print("未找到舊模型，從頭開始訓練。")



    total_episodes = 300
    max_steps = 2048
    episode_rewards = []

    for episode in range(total_episodes):
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        obs = env.reset()
        ep_reward = 0

        for _ in range(max_steps):
            action, logp = agent.select_action(obs)
            value = agent.model(torch.tensor(obs, dtype=torch.float32).to(device))[1].item()
            next_obs, reward, done, _ = env.step(action)

            obs_buf.append(obs)
            act_buf.append(action)
            logp_buf.append(logp.item())
            rew_buf.append(reward)
            val_buf.append(value)
            done_buf.append(done)

            obs = next_obs
            ep_reward += reward

            if np.any(done):
                break

        next_value = agent.model(torch.tensor(obs, dtype=torch.float32).to(device))[1].item()
        returns = agent.compute_returns(rew_buf, done_buf, val_buf, next_value)
        agent.train_step(obs_buf, act_buf, logp_buf, returns, val_buf)
        episode_rewards.append(ep_reward)

        print(f"Episode {episode+1} | Reward: {ep_reward:.2f}")

    # 儲存模型
    os.makedirs("model", exist_ok=True)
    save_path = "model/ppo_soccer_model_v2.pt"
    torch.save(agent.model.state_dict(), save_path) 
    print(f"模型已儲存至 {os.path.abspath(save_path)}")

    # 畫出 reward 曲線
    plt.plot(episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("PPO Training Reward Curve")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    train()


