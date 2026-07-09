import torch

from line_environment import LineEnvironment


def test_integer_observations_and_boundaries() -> None:
    env = LineEnvironment(n=4, n_envs=3)

    obs = env.reset()
    assert torch.equal(obs, torch.tensor([2, 2, 2]))

    obs = env.reset(states=torch.tensor([0, 1, 3]))
    assert torch.equal(obs, torch.tensor([0, 1, 3]))

    obs, reward, terminated, truncated, info = env.step(torch.tensor([0, 2, 2]))
    assert torch.equal(obs, torch.tensor([0, 2, 3]))
    assert torch.equal(info["states"], obs)
    assert torch.equal(reward, torch.zeros(3))
    assert not terminated.any()
    assert not truncated.any()


def test_one_hot_observations() -> None:
    env = LineEnvironment(n=4, n_envs=2, observation_mode="one_hot")
    obs = env.reset(states=torch.tensor([1, 3]))

    assert obs.shape == (2, 4)
    assert torch.equal(obs, torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))


def test_truncation() -> None:
    env = LineEnvironment(n=8, n_envs=2, max_steps=2)

    _, _, _, truncated, _ = env.step(torch.tensor([1, 1]))
    assert not truncated.any()

    _, _, _, truncated, _ = env.step(torch.tensor([1, 1]))
    assert truncated.all()


def test_partial_reset() -> None:
    env = LineEnvironment(n=8, n_envs=3, max_steps=4)
    env.reset(states=torch.tensor([2, 3, 4]))
    env.step(torch.tensor([2, 2, 2]))

    obs = env.reset(states=torch.tensor([0, 0, 0]), env_mask=torch.tensor([True, False, True]))

    assert torch.equal(obs, torch.tensor([0, 4, 0]))
    assert torch.equal(env.steps, torch.tensor([0, 1, 0]))


def run_all_checks() -> None:
    test_integer_observations_and_boundaries()
    test_one_hot_observations()
    test_truncation()
    test_partial_reset()


def run_random_trajectory(
    observation_mode: str,
    n: int = 16,
    n_steps: int = 12,
    seed: int = 0,
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    env = LineEnvironment(n=n, observation_mode=observation_mode)
    initial_state = torch.randint(n, (), generator=generator)
    obs = env.reset(states=initial_state)

    print(f"\n{observation_mode} trajectory")
    print(f"initial_state={int(env.states.item())}, observation={obs.tolist()}")
    print("step action state observation")

    for step in range(1, n_steps + 1):
        action = torch.randint(3, (), generator=generator)
        obs, _, _, _, info = env.step(action)
        print(f"{step:>4} {int(action.item()):>6} {int(info['states'].item()):>5} {obs.tolist()}")


if __name__ == "__main__":
    run_all_checks()
    print("all checks passed")
    run_random_trajectory("integer", seed=1)
    run_random_trajectory("one_hot", seed=2)
