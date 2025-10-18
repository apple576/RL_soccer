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
class RecurrentActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 128)
        self.lstm = nn.LSTM(128, hidden_size, batch_first=True)
        self.policy = nn.Linear(hidden_size, act_dim)
        self.value = nn.Linear(hidden_size, 1)
        self.hidden_size = hidden_size

    def forward(self, obs, hidden_state):
        # obs shape: (batch, seq_len, obs_dim)
        x = torch.relu(self.fc1(obs))
        x, hidden_state = self.lstm(x, hidden_state)
        logits = self.policy(x)
        value = self.value(x)
        return logits, value, hidden_state

    def init_hidden(self, batch_size=1):
        h = torch.zeros(1, batch_size, self.hidden_size).to(device)
        c = torch.zeros(1, batch_size, self.hidden_size).to(device)
        return (h, c)

# ========================
# PPO Algorithm
# ========================
class PPOAgent:
    def __init__(self, obs_dim, act_dim, gamma=0.99, lr=3e-4, clip_eps=0.2):
        self.model = RecurrentActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_eps = clip_eps

    @torch.no_grad()
    def select_action(self, obs, hidden_state, deterministic=False):     # [CHANGE]
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        logits, _, hidden_state = self.model(obs_t, hidden_state)
        logits = logits.squeeze(0)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = torch.argmax(probs, dim=-1) if deterministic else dist.sample()
        return action.item(), dist.log_prob(action), hidden_state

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
        advantages = (returns - values).detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs = obs.unsqueeze(0) 
        hidden = self.model.init_hidden(batch_size=1)

        for _ in range(update_epochs):
            logits, new_values, _ = self.model(obs, hidden)
            logits = logits.squeeze(0)
            new_values = new_values.squeeze(0)
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            log_probs_new = dist.log_prob(actions)

            ratios = torch.exp(log_probs_new - log_probs_old)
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
    def __init__(self, env):
        super().__init__(env)
        self.prev_ball_pos = None
        self.prev_dist_ball_to_goal  = None
        self.has_ball = False
        self.goal_estimates = [np.array([16.0, 0.0])]  # 預設球門
        self.lidar_to_real_ratio = 22

    def reset(self, **kwargs):
        """環境重置時，清空距離紀錄"""
        self.prev_ball_pos = None
        self.prev_dist_ball_to_goal  = None
        self.has_ball = False
        self.goal_estimates = [np.array([16.0, 0.0])] 
        self.lidar_to_real_ratio = 22
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        reward_dense = 0
        penalty_dense = 0

        player_pos = np.array(info['player_info']['position'])
        ball_pos = np.array(info['ball_info']['position'])
        ball_distance = np.linalg.norm(player_pos - ball_pos)

        reward_dense += 0.00001 / (1.0 + 5.0 * ball_distance)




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



        if (1.0 in front_goal_flags) :
            goal_idx = int(np.where(front_goal_flags == 1.0)[0][0])
            goal_lidar_dist = front_distances[goal_idx]
            corrected_dist = goal_lidar_dist * self.lidar_to_real_ratio



            angle_from_front = (goal_idx - 6) * 12
            angle_env  = info['player_info']['rotation_y'] + angle_from_front  # in deg
            absolute_angle = np.deg2rad(90 - angle_env)
            x, y = info['player_info']['position']
            player_pos = np.array([x, y])
            

            # 球門估計位置
            goal_estimate = player_pos + corrected_dist * np.array([np.cos(absolute_angle), np.sin(absolute_angle)])
            if (15 <= goal_estimate[0] <= 17) and (-3 <= goal_estimate[1] <= 3):
                if len(self.goal_estimates) < 2:
                    self.goal_estimates.append(goal_estimate)
            

        if len(self.goal_estimates) == 1:
            last_goal_estimate = self.goal_estimates[0]
        elif len(self.goal_estimates) == 2:
            last_goal_estimate = self.goal_estimates[1]

        dist_ball_to_goal = np.linalg.norm(ball_pos - last_goal_estimate)
        reward_dense += 0.00005 / (1.0 + dist_ball_to_goal)

        if self.prev_dist_ball_to_goal is not None:
            if dist_ball_to_goal < self.prev_dist_ball_to_goal - 0.05:
                reward_dense += 0.0006  # 向目標方向前進的強獎勵
            elif dist_ball_to_goal > self.prev_dist_ball_to_goal + 0.05:
                penalty_dense += 0.00004  # 反方向走懲罰
        self.prev_dist_ball_to_goal = dist_ball_to_goal


        if self.prev_ball_pos is not None and len(self.goal_estimates) > 0:
            ball_vec = ball_pos - self.prev_ball_pos
            goal_vec = self.goal_estimates[-1] - self.prev_ball_pos

            if np.linalg.norm(ball_vec) > 0.05:  # 有顯著移動才判斷方向
                cos_sim = np.dot(ball_vec, goal_vec) / (np.linalg.norm(ball_vec) * np.linalg.norm(goal_vec) + 1e-6)
                if cos_sim > 0.7:
                    reward_dense += 0.0004
                else:
                    penalty_dense += 0.00002  # 往錯方向踢
            else:
                penalty_dense += 0.0001  # 幾乎沒踢
        self.prev_ball_pos = ball_pos.copy()
 

        # --- 每步時間成本 ---
        penalty_dense += 0.0001

        ### --- 總 reward ---
        total_reward = reward * 4  + reward_dense - penalty_dense
        return obs, total_reward, done, info


# ========================
# Training Loop
# ========================
def train():
    MODEL_PATH = "model/ppo_soccer_model_v5.pt"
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



    total_episodes = 500
    max_steps = 2048
    episode_rewards = []

    for episode in range(total_episodes):
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        obs = env.reset()
        ep_reward = 0
        hidden_state = agent.model.init_hidden(batch_size=1)

        for _ in range(max_steps):
            action, logp, hidden_state = agent.select_action(obs, hidden_state)
            value = agent.model(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0),hidden_state)[1].item()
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
                hidden_state = agent.model.init_hidden(batch_size=1)
                break

        next_value = agent.model(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0),hidden_state)[1].item()
        returns = agent.compute_returns(rew_buf, done_buf, val_buf, next_value)
        agent.train_step(obs_buf, act_buf, logp_buf, returns, val_buf)
        episode_rewards.append(ep_reward)

        print(f"Episode {episode+1} | Reward: {ep_reward:.2f}")

    # 儲存模型
    os.makedirs("model", exist_ok=True)
    save_path = "model/ppo_soccer_model_v6.pt"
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


