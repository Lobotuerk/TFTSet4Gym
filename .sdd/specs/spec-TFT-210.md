# Technical Specification: Thread-Safe Combat State (TFT-210)

## 1. File Structure Changes

**Modify:**
- `TFTSet4Gym/tft_set4_gym/combat_state.py`
- `TFTSet4Gym/tft_set4_gym/field.py`
- `TFTSet4Gym/tft_set4_gym/items.py`
- `TFTSet4Gym/tft_set4_gym/origin_class.py`
- `TFTSet4Gym/tft_set4_gym/champion.py`
- `TFTSet4Gym/tft_set4_gym/champion_functions.py`
- `TFTSet4Gym/tft_set4_gym/player.py`

## 2. Interfaces & Signatures

### `combat_state.py`
- Update `CombatState.reset()` to initialize the following properties to replace global state:
  - `self.coordinates = [[None] * 7 for _ in range(8)]`
  - `self.bramble_vest_list = []`
  - `self.deathblade_list = []`
  - `self.frozen_heart_list = []`
  - `self.gargoyle_stoneplate_list = []`
  - `self.hextech_gunblade_list = []`
  - `self.ionic_spark_list = []`
  - `self.last_whisper_list = []`
  - `self.statikk_shiv_list = []`
  - `self.titans_resolve_list = []`
  - `self.cultist_stars = {'blue': 0, 'red': 0}`
  - `self.total_health_teams = {'blue': 0, 'red': 0}`
  - `self.galio_spawn_time = {'blue': 0, 'red': 0}`
  - `self.amounts = { ... }` (Copy the 26 origin traits initial dictionary structure from `origin_class.py` into here).
  - `self.divine_attack_list = []`
  - `self.divine_list = []`
  - `self.elderwood_list = {'blue': 0, 'red': 0}`
  - `self.spirit_list = []`
  - `self.duelist_helper_list = []`
  - `self.shade_helper_list = []`

### `field.py`
- Import `get_state` from `combat_state`.
- Replace all references to module-level `coordinates` with `get_state().coordinates`.
- Ensure no re-declaration of `coordinates` at the module level.

### `items.py`
- Import `get_state` from `combat_state`.
- Replace all module-level item lists (`bramble_vest_list`, `deathblade_list`, etc.) and all internal references to them with their `get_state().<list_name>` equivalents.
- Replace all references to `origin_class.amounts` with `get_state().amounts`.

### `origin_class.py`
- Import `get_state` from `combat_state`.
- Remove module-level variables: `cultist_stars`, `total_health_teams`, `galio_spawn_time`, `amounts`, `divine_attack_list`, `divine_list`, `elderwood_list`, `spirit_list`, `duelist_helper_list`, `shade_helper_list`, `game_compositions`, and `game_comp_tiers`.
- Remove `global total_health_teams`.
- Replace internal references to these origin tracking variables with `get_state().<variable_name>`.
- **Refactor `team_origin_class(player)`**: Instead of updating and returning the global `game_compositions[player.player_num]`, update and return `player.team_composition`. Ensure it loops over `player.team_composition` instead of `game_compositions`.

### `player.py`
- Remove all references to `origin_class.game_compositions` and `origin_class.game_comp_tiers`.
- Inside `Player.__init__`, replace:
  ```python
  self.team_composition = origin_class.game_compositions[self.player_num]
  self.team_tiers = origin_class.game_comp_tiers[self.player_num]
  ```
  with deep copies of `origin_class.team_traits`:
  ```python
  import copy
  self.team_composition = copy.deepcopy(origin_class.team_traits)
  self.team_tiers = copy.deepcopy(origin_class.team_traits)
  ```
- Remove the redundant writeback in `add_to_bench`: `origin_class.game_comp_tiers[self.player_num] = self.team_tiers`.

### `champion.py` & `champion_functions.py`
- In `champion_functions.py`, change `origin_class.amounts` to `get_state().amounts` and `origin_class.total_health_teams` to `get_state().total_health_teams`.
- In `champion.py`, change all `origin_class.<variable>` references to `get_state().<variable>`.
- In `champion.py` `reset_global_variables()`, remove all manual resetting logic for `field.coordinates`, `items.<lists>`, and `origin_class.<lists>`, since `get_state().reset()` natively resets the thread-local properties. The function should simply be:
  ```python
  def reset_global_variables():
      combat_reset()
      get_state().reset()
  ```

## 3. Edge Cases
- **Data Races:** By moving all combat mutable state to `CombatState` which leverages `threading.local()`, we fully isolate variables across threads. The previous bug allowed threads to retrieve enemy champions created by other threads via `field.coordinates`, causing concurrent mutation of `champion.shields` arrays.
- **Player-specific Composition Data Race:** `origin_class.game_compositions` was previously shared globally. By transitioning `team_composition` and `team_tiers` to fully encapsulated attributes of the `player` object, we ensure planning phase mutations do not cause race conditions.

## 4. Testing Strategy
- The test suite `tests/test_origin_class_thread_safety.py` already checks `duelist_helper_list` and `shade_helper_list` thread safety. Ensure existing tests continue to pass.
- `tests/test_shield_handling.py` coverage must pass correctly without raising `IndexError` or `ValueError` races. All existing single-threaded combat logic tests (`test_champion_health_attribute.py`, `test_frozen_heart.py`, `test_moonlight.py`) must pass since the single-thread behavior remains unchanged.