"""Script to inspect the relay_kitchen dataset structure and statistics."""
import numpy as np
import torch
from pathlib import Path

# Dataset path
data_dir = Path("dataset/vqbet_datasets_for_release/relay_kitchen")

# Load the data
print("=" * 60)
print("Loading Relay Kitchen Dataset")
print("=" * 60)

observations = np.load(data_dir / "observations_seq.npy")
actions = np.load(data_dir / "actions_seq.npy")
masks = np.load(data_dir / "existence_mask.npy")
onehot_goals = torch.load(data_dir / "onehot_goals.pth")

print("\n📊 Dataset Structure:")
print(f"  Observations shape: {observations.shape}")
print(f"    Format: (timesteps, num_trajectories, obs_dim)")
print(f"  Actions shape: {actions.shape}")
print(f"    Format: (timesteps, num_trajectories, action_dim)")
print(f"  Masks shape: {masks.shape}")
print(f"  Onehot goals shape: {onehot_goals.shape}")

# Calculate statistics
num_timesteps, num_trajectories, action_dim = actions.shape
valid_actions = actions[masks.astype(bool)]

print(f"\n📈 Dataset Statistics:")
print(f"  Number of trajectories: {num_trajectories}")
print(f"  Max trajectory length: {num_timesteps}")
print(f"  Action dimension: {action_dim}")
print(f"  Total valid timesteps: {masks.sum():.0f}")
print(f"  Average trajectory length: {masks.sum(axis=0).mean():.1f}")

print(f"\n🎯 Action Statistics:")
print(f"  Min values per dimension: {valid_actions.min(axis=0)}")
print(f"  Max values per dimension: {valid_actions.max(axis=0)}")
print(f"  Mean values per dimension: {valid_actions.mean(axis=0)}")
print(f"  Std values per dimension: {valid_actions.std(axis=0)}")

# Check a few example trajectories
print(f"\n📝 Example Trajectory Lengths:")
for i in range(min(5, num_trajectories)):
    traj_len = int(masks[:, i].sum())
    print(f"  Trajectory {i}: {traj_len} timesteps")

# Check goal distribution
print(f"\n🎯 Goal Distribution (onehot encoding):")
print(f"  Goals are encoded as one-hot vectors for kitchen tasks")
print(f"  Unique goal combinations: {len(torch.unique(onehot_goals, dim=1))}")

print("\n" + "=" * 60)
print("✅ Dataset inspection complete!")
print("=" * 60)

# Additional info about the kitchen environment
print("\n📚 Kitchen Environment Info:")
print("  The relay kitchen environment uses a Franka robot (9 DOF)")
print("  Action space: 9D continuous control")
print("  Observation space: 60D (robot state + object states)")
print("  Tasks include: microwave, kettle, burners, cabinets, etc.")


