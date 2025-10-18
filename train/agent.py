import os
from gym_unity.envs import ActionFlattener
import numpy as np
import torch
from soccer_twos import AgentInterface

from .model import RecurrentActorCritic, PPOAgent



class TeamAgent(AgentInterface):
    def __init__(self, env):
        self.name = "The teacher let me pass"
        # use flattened, Discrete actions instead of default MultiDiscrete
        self.flattener = ActionFlattener(env.action_space.nvec)
        self.hidden_states = {}
        obs_dim = env.observation_space.shape[0]
        act_dim = np.prod(env.action_space.nvec)
  
        # check if weights exist, load weights & put model in eval mode
        # === 載入模型 ===
        attack_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "ppo_soccer_model_v6.pt")
        
        '''
        # === 載入防守模型 ===  之後要改
        defense_path = "model/ppo_defense.pt"
        defense_model = ActorCritic(obs_dim=336, act_dim=27).to("cuda")
        defense_model.load_state_dict(torch.load(defense_path))
        defense_model.eval()
        self.defense_agent = PPOAgent(336, 27)
        self.defense_agent.model = defense_model
        '''
        #以下之後要改
        if os.path.exists(attack_path):
            attack_model = RecurrentActorCritic(obs_dim=obs_dim, act_dim=act_dim).to("cuda")
            attack_model.load_state_dict(torch.load(attack_path, map_location="cuda"))
            attack_model.eval()
            self.attack_agent = PPOAgent(obs_dim, act_dim)
            self.attack_agent.model = attack_model
            print("PPO 攻擊模型已成功載入")
        else:
            print("找不到攻擊模型路徑:", attack_path)

    def act(self, observation):
        """The act method is called when the agent is asked to act.
        Args:
            observation: a dictionary where keys are team member ids and
                values are their corresponding observations of the environment,
                as numpy arrays.
        Returns:
            action: a dictionary where keys are team member ids and values
                are their corresponding actions, as np.arrays.
        """
        actions = {}
        # for each team player
        for player_id, obs in observation.items():
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to("cuda")

            if player_id not in self.hidden_states:
                self.hidden_states[player_id] = self.attack_agent.model.init_hidden(batch_size=1)

            hidden_state = self.hidden_states[player_id]


            # === 決定該用哪個模型 === 之後要改
            if player_id == 0:  # 例如 "red_0" → 攻擊手
                action, _, new_hidden  = self.attack_agent.select_action(obs_tensor, hidden_state, deterministic=True)
            elif player_id == 1:  # 例如 "red_1" → 防守者
                action, _, new_hidden  = self.attack_agent.select_action(obs_tensor, hidden_state, deterministic=True)

            self.hidden_states[player_id] = new_hidden

            action = int(action)
            actions[player_id] = self.flattener.lookup_action(action)

        assert actions  # 防止 actions 為空
        return actions
