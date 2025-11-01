"""
Multi-Agent Airspace Pricing System
MARL-based dynamic airspace management with pricing optimization
"""

import numpy as np
import gym
from gym import spaces
import ray
from ray.rllib.agents.ppo import PPOTrainer
import matplotlib.pyplot as plt
import json
from typing import Dict, List, Tuple
import logging

class AirspaceEnvironment(gym.Env):
    """
    Multi-agent airspace environment for reinforcement learning
    
    Simulates airspace with multiple aircraft agents competing for slots
    through dynamic pricing mechanisms
    """
    
    def __init__(self, config: Dict = None):
        super().__init__()
        
        # Default configuration
        self.config = config or {
            'num_agents': 100,
            'airspace_size': [1000, 1000, 500],  # km
            'max_velocity': 50,  # km/h
            'dt': 0.1,  # time step in hours
            'safety_radius': 5,  # km
            'max_price': 100.0,  # $/hour
            'base_capacity': 50  # aircraft per zone
        }
        
        self.num_agents = self.config['num_agents']
        self.airspace_size = self.config['airspace_size']
        self.dt = self.config['dt']
        
        # Define action and observation spaces
        self.action_space = spaces.Box(
            low=np.array([-self.config['max_velocity'], 
                         -self.config['max_velocity'], 
                         -10, 
                         0.1]),
            high=np.array([self.config['max_velocity'], 
                          self.config['max_velocity'], 
                          10, 
                          self.config['max_price']]),
            dtype=np.float32
        )
        
        # Observation: [pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, 
        #               nearby_agents, current_price, goal_x, goal_y, goal_z]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32
        )
        
        # Initialize components
        self.pricing_engine = DynamicPricingEngine(self.config)
        self.safety_monitor = SafetyMonitor(self.config)
        
        # Environment state
        self.agents = []
        self.current_step = 0
        self.max_steps = 1000
        
        # Metrics tracking
        self.metrics = {
            'throughput': [],
            'safety_violations': [],
            'revenue': [],
            'average_delay': []
        }
        
        self.logger = self._setup_logging()
        
    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO)
        return logging.getLogger(__name__)
        
    def reset(self):
        """Reset environment to initial state"""
        self.agents = self._initialize_agents()
        self.current_step = 0
        self.metrics = {k: [] for k in self.metrics.keys()}
        return self._get_observations()
        
    def _initialize_agents(self) -> List[Dict]:
        """Initialize agent positions and goals"""
        agents = []
        
        for i in range(self.num_agents):
            # Random starting position
            start_pos = np.random.uniform(
                [0, 0, 100], 
                [self.airspace_size[0], self.airspace_size[1], self.airspace_size[2]]
            )
            
            # Random goal position
            goal_pos = np.random.uniform(
                [0, 0, 100], 
                [self.airspace_size[0], self.airspace_size[1], self.airspace_size[2]]
            )
            
            agent = {
                'id': i,
                'position': start_pos,
                'velocity': np.zeros(3),
                'goal': goal_pos,
                'arrival_time': self.current_step,
                'completed': False,
                'total_cost': 0.0
            }
            agents.append(agent)
            
        return agents
        
    def step(self, actions: Dict) -> Tuple[Dict, Dict, Dict, Dict]:
        """Execute one environment step"""
        
        # Extract actions for each agent
        agent_actions = []
        for i in range(self.num_agents):
            if f'agent_{i}' in actions:
                agent_actions.append(actions[f'agent_{i}'])
            else:
                # Default action if agent not provided
                agent_actions.append(np.array([0, 0, 0, 1.0]))
                
        # Process agent movements and bids
        new_positions = []
        bids = []
        
        for i, action in enumerate(agent_actions):
            if not self.agents[i]['completed']:
                velocity = action[:3]
                bid_price = action[3]
                
                # Update agent velocity and position
                self.agents[i]['velocity'] = velocity
                new_pos = self.agents[i]['position'] + velocity * self.dt
                new_positions.append(new_pos)
                bids.append(bid_price)
            else:
                new_positions.append(self.agents[i]['position'])
                bids.append(0.0)
                
        # Run dynamic pricing auction
        winners, clearing_price = self.pricing_engine.run_auction(bids, new_positions)
        
        # Check safety constraints
        safety_violations = self.safety_monitor.check_violations(new_positions)
        
        # Update agent positions (only winners move)
        for i, agent in enumerate(self.agents):
            if i in winners and not safety_violations[i]:
                agent['position'] = new_positions[i]
                agent['total_cost'] += clearing_price * self.dt
                
        # Check for goal completions
        self._check_goal_completions()
        
        # Calculate rewards
        rewards = self._calculate_rewards(winners, clearing_price, safety_violations)
        
        # Update metrics
        self._update_metrics(winners, clearing_price, safety_violations)
        
        # Get new observations
        observations = self._get_observations()
        
        # Check termination
        done = self._check_termination()
        
        # Additional info
        info = {
            'throughput': len([a for a in self.agents if a['completed']]),
            'average_price': clearing_price,
            'safety_violations': sum(safety_violations),
            'step': self.current_step
        }
        
        self.current_step += 1
        
        return observations, rewards, done, info
        
    def _get_observations(self) -> Dict:
        """Get observations for all agents"""
        observations = {}
        
        for i, agent in enumerate(self.agents):
            if not agent['completed']:
                # Count nearby agents
                nearby_count = 0
                for other in self.agents:
                    if other['id'] != agent['id']:
                        distance = np.linalg.norm(agent['position'] - other['position'])
                        if distance < 50:  # Within 50km
                            nearby_count += 1
                            
                # Current price (last clearing price)
                current_price = self.pricing_engine.get_current_price()
                
                obs = np.array([
                    agent['position'][0], agent['position'][1], agent['position'][2],
                    agent['velocity'][0], agent['velocity'][1], agent['velocity'][2],
                    nearby_count,
                    current_price,
                    agent['goal'][0], agent['goal'][1], agent['goal'][2]
                ], dtype=np.float32)
                
                observations[f'agent_{i}'] = obs
                
        return observations
        
    def _calculate_rewards(self, winners: List[int], clearing_price: float, 
                          safety_violations: List[bool]) -> Dict:
        """Calculate rewards for each agent"""
        rewards = {}
        
        for i, agent in enumerate(self.agents):
            if agent['completed']:
                continue
                
            reward = 0.0
            
            # Goal proximity reward
            goal_distance = np.linalg.norm(agent['position'] - agent['goal'])
            reward += -goal_distance * 0.01  # Penalty for being far from goal
            
            # Movement reward (if won auction)
            if i in winners:
                reward += 10.0  # Base reward for moving
                reward -= clearing_price * 0.1  # Cost penalty
                
            # Safety penalty
            if safety_violations[i]:
                reward -= 100.0  # Large penalty for safety violation
                
            # Goal completion bonus
            if goal_distance < 10 and not agent['completed']:
                reward += 1000.0  # Large bonus for reaching goal
                agent['completed'] = True
                
            # Time penalty (encourage efficiency)
            reward -= 0.1  # Small penalty for each time step
            
            rewards[f'agent_{i}'] = reward
            
        return rewards
        
    def _check_goal_completions(self):
        """Check which agents have reached their goals"""
        for agent in self.agents:
            if not agent['completed']:
                goal_distance = np.linalg.norm(agent['position'] - agent['goal'])
                if goal_distance < 10:  # Within 10km of goal
                    agent['completed'] = True
                    
    def _update_metrics(self, winners: List[int], clearing_price: float, 
                       safety_violations: List[bool]):
        """Update performance metrics"""
        completed_agents = len([a for a in self.agents if a['completed']])
        self.metrics['throughput'].append(completed_agents)
        self.metrics['safety_violations'].append(sum(safety_violations))
        self.metrics['revenue'].append(clearing_price * len(winners) * self.dt)
        
        # Calculate average delay
        total_delay = sum([self.current_step - a['arrival_time'] 
                          for a in self.agents if a['completed']])
        avg_delay = total_delay / max(1, completed_agents)
        self.metrics['average_delay'].append(avg_delay)
        
    def _check_termination(self) -> Dict:
        """Check if episode should terminate"""
        # All agents completed or max steps reached
        all_completed = all(agent['completed'] for agent in self.agents)
        max_steps_reached = self.current_step >= self.max_steps
        
        return {'__all__': all_completed or max_steps_reached}
        
    def render(self, mode='human'):
        """Render the environment (optional)"""
        if mode == 'human':
            # Simple text-based rendering
            completed = len([a for a in self.agents if a['completed']])
            print(f"Step {self.current_step}: {completed}/{self.num_agents} completed")


class DynamicPricingEngine:
    """Implements VCG auction mechanism for airspace slot allocation"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.price_history = []
        self.capacity_zones = self._initialize_zones()
        
    def _initialize_zones(self) -> Dict:
        """Initialize airspace zones with capacities"""
        # Divide airspace into grid zones
        zones = {}
        grid_size = 100  # km
        
        for x in range(0, self.config['airspace_size'][0], grid_size):
            for y in range(0, self.config['airspace_size'][1], grid_size):
                zone_id = f"zone_{x}_{y}"
                zones[zone_id] = self.config['base_capacity']
                
        return zones
        
    def run_auction(self, bids: List[float], positions: List[np.ndarray]) -> Tuple[List[int], float]:
        """Run VCG auction for airspace slots"""
        
        # Calculate zone demands
        zone_demands = self._calculate_zone_demand(positions)
        
        # Sort bids in descending order
        sorted_bids = sorted(enumerate(bids), key=lambda x: x[1], reverse=True)
        
        winners = []
        total_capacity = sum(self.capacity_zones.values())
        
        # Allocate slots based on highest bids and capacity constraints
        for agent_idx, bid in sorted_bids:
            if len(winners) < total_capacity:
                agent_zone = self._get_zone(positions[agent_idx])
                if self._zone_has_capacity(agent_zone, winners, positions):
                    winners.append(agent_idx)
                    
        # Calculate clearing price (second-price auction)
        if len(winners) > 0 and len(sorted_bids) > len(winners):
            clearing_price = sorted_bids[len(winners)][1]
        elif len(winners) > 0:
            clearing_price = sorted_bids[-1][1]
        else:
            clearing_price = 0.0
            
        self.price_history.append(clearing_price)
        return winners, clearing_price
        
    def _calculate_zone_demand(self, positions: List[np.ndarray]) -> Dict:
        """Calculate demand for each zone"""
        demands = {zone: 0 for zone in self.capacity_zones.keys()}
        
        for pos in positions:
            zone = self._get_zone(pos)
            if zone in demands:
                demands[zone] += 1
                
        return demands
        
    def _get_zone(self, position: np.ndarray) -> str:
        """Get zone ID for a position"""
        x_zone = int(position[0] // 100) * 100
        y_zone = int(position[1] // 100) * 100
        return f"zone_{x_zone}_{y_zone}"
        
    def _zone_has_capacity(self, zone: str, current_winners: List[int], 
                          positions: List[np.ndarray]) -> bool:
        """Check if zone has remaining capacity"""
        if zone not in self.capacity_zones:
            return False
            
        # Count current winners in this zone
        zone_count = 0
        for winner_idx in current_winners:
            if self._get_zone(positions[winner_idx]) == zone:
                zone_count += 1
                
        return zone_count < self.capacity_zones[zone]
        
    def get_current_price(self) -> float:
        """Get current/last clearing price"""
        return self.price_history[-1] if self.price_history else 0.0


class SafetyMonitor:
    """Monitors and enforces safety constraints"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.safety_radius = config['safety_radius']
        
    def check_violations(self, positions: List[np.ndarray]) -> List[bool]:
        """Check for safety violations between aircraft"""
        violations = [False] * len(positions)
        
        for i, pos1 in enumerate(positions):
            for j, pos2 in enumerate(positions):
                if i != j:
                    distance = np.linalg.norm(pos1 - pos2)
                    if distance < self.safety_radius:
                        violations[i] = True
                        violations[j] = True
                        
        return violations


def create_training_config():
    """Create configuration for MARL training"""
    config = {
        "env": AirspaceEnvironment,
        "env_config": {
            'num_agents': 50,  # Start with smaller number
            'airspace_size': [500, 500, 300],
            'max_velocity': 30,
            'dt': 0.1,
            'safety_radius': 5,
            'max_price': 50.0,
            'base_capacity': 25
        },
        "multiagent": {
            "policies": {
                "aircraft_policy": (None, 
                                  spaces.Box(low=-np.inf, high=np.inf, shape=(11,)), 
                                  spaces.Box(low=np.array([-30, -30, -10, 0.1]), 
                                           high=np.array([30, 30, 10, 50.0])), 
                                  {})
            },
            "policy_mapping_fn": lambda agent_id: "aircraft_policy",
        },
        "num_workers": 4,
        "num_envs_per_worker": 2,
        "train_batch_size": 4000,
        "sgd_minibatch_size": 256,
        "num_sgd_iter": 10,
        "lr": 3e-4,
        "gamma": 0.99,
        "lambda": 0.95,
        "clip_param": 0.2,
        "framework": "tf2",
    }
    
    return config


if __name__ == "__main__":
    print("🛩️  Multi-Agent Airspace Pricing System")
    print("=" * 60)
    
    # Initialize Ray
    try:
        ray.init(ignore_reinit_error=True)
        print("✅ Ray initialized successfully")
    except Exception as e:
        print(f"⚠️  Ray initialization failed: {e}")
        print("Running in single-threaded mode...")
        
    # Create environment for testing
    env_config = {
        'num_agents': 20,
        'airspace_size': [200, 200, 100],
        'max_velocity': 25,
        'dt': 0.1,
        'safety_radius': 5,
        'max_price': 30.0,
        'base_capacity': 10
    }
    
    env = AirspaceEnvironment(env_config)
    
    print(f"Environment created with {env.num_agents} agents")
    print(f"Airspace size: {env.airspace_size}")
    
    # Run demo episode
    observations = env.reset()
    total_reward = {f'agent_{i}': 0 for i in range(env.num_agents)}
    
    print("\n🚀 Running demo episode...")
    
    for step in range(100):
        # Generate random actions for demo
        actions = {}
        for agent_id in observations.keys():
            actions[agent_id] = env.action_space.sample()
            
        observations, rewards, done, info = env.step(actions)
        
        # Accumulate rewards
        for agent_id, reward in rewards.items():
            total_reward[agent_id] += reward
            
        # Print progress every 20 steps
        if step % 20 == 0:
            completed = info['throughput']
            avg_price = info['average_price']
            violations = info['safety_violations']
            
            print(f"Step {step:3d}: "
                  f"Completed: {completed:2d}/{env.num_agents}, "
                  f"Price: ${avg_price:5.1f}, "
                  f"Violations: {violations}")
                  
        if done['__all__']:
            print(f"Episode completed at step {step}")
            break
            
    # Final results
    completed_agents = len([a for a in env.agents if a['completed']])
    success_rate = completed_agents / env.num_agents
    avg_reward = np.mean(list(total_reward.values()))
    
    print(f"\n📊 Episode Results:")
    print(f"Success Rate: {success_rate:.1%} ({completed_agents}/{env.num_agents})")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Total Revenue: ${sum(env.metrics['revenue']):.2f}")
    print(f"Safety Violations: {sum(env.metrics['safety_violations'])}")
    
    print("\n✅ Demo completed successfully!")
    
    # Cleanup
    try:
        ray.shutdown()
    except:
        pass