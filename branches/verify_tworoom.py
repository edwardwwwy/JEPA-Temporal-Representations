"""Optional independent replay check with stable-worldmodel 0.1.1's TwoRoom-v1."""
import numpy as np

from baseline.archive_io import open_h5_prefix
from baseline.official_tworoom import DATA_URL, LOCAL, PREFIX_BYTES, PREFIX_SHA, get_asset
from branches.tworoom import OUTPUT, advance, render


def verify(env):
    prefix = get_asset(LOCAL / "prefix.zst", DATA_URL, PREFIX_SHA, PREFIX_BYTES)
    contact = np.zeros(2, dtype=int)
    with open_h5_prefix(prefix, "tworoom.h5") as (ds, _), np.load(OUTPUT, allow_pickle=False) as data:
        episodes, times = data["episode_id"], data["current_step"]
        offsets = ds["ep_offset"][:32]
        for i, (episode, step) in enumerate(zip(episodes, times, strict=True)):
            state = ds["observation"][offsets[episode] + step]
            start = state[:2].astype(np.float32)
            for branch in (0, 1):
                env.reset(options={"variation": [], "state": start, "target_state": state[2:4]})
                actions = data["raw_actions"][i, branch, -1]
                reference = advance(start, actions)
                touched = False
                for j, action in enumerate(actions):
                    proposed = env.agent_position.numpy().copy() + 5 * np.clip(action, -1, 1)
                    _, _, done, _, _ = env.step(action)
                    pos = env.agent_position.numpy()
                    np.testing.assert_array_equal(pos, reference[j])
                    assert done == data["goal_reached_by_step"][i, branch, j]
                    touched |= np.any(np.abs(pos - proposed) > 1e-5)
                np.testing.assert_array_equal(pos, data["future_xy"][i, branch])
                np.testing.assert_array_equal(env.render(), render(pos))
                contact[branch] += touched
    print("All positions, termination flags and endpoint images matched;",
          "branches with a collision or border clamp (A/B):", contact.tolist())


if __name__ == "__main__":
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv
    verify(TwoRoomEnv())
