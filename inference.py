import asyncio
from typing import List

from my_env import DeliveryEnv


MAX_STEPS = 10


def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step, action, reward, done, error):
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={error}",
        flush=True,
    )


def log_end(success, steps, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}", flush=True)


def distance(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5


def choose_next(current, locations, visited):
    best = None
    best_dist = float("inf")

    for i, loc in enumerate(locations):
        if i not in visited:
            d = distance(current, loc)
            if d < best_dist:
                best_dist = d
                best = i

    return best


async def main():
    env = DeliveryEnv()

    locations = env.locations
    rewards: List[float] = []
    visited = set()

    log_start(task="delivery", env="delivery_env", model="rule-based")

    result = await env.reset()
    current = result.observation.location
    visited.add(0)

    steps_taken = 0

    for step in range(1, MAX_STEPS + 1):
        action_idx = choose_next(current, locations, visited)

        if action_idx is None:
            break

        result = await env.step(action_idx)

        reward = result.reward
        done = result.done

        rewards.append(reward)
        steps_taken = step

        log_step(
            step=step,
            action=str(action_idx),
            reward=reward,
            done=done,
            error="null",
        )

        current = locations[action_idx]
        visited.add(action_idx)

        if done:
            break

    success = True if sum(rewards) > 0 else False

    await env.close()

    log_end(success, steps_taken, rewards)


if __name__ == "__main__":
    asyncio.run(main())