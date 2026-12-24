from . import config as config
import numpy as np
from . import champion as champion
from .stats import COST

# Pre-computed champion name to index mapping
COST_INDEX = {name: i - 1 for i, name in enumerate(COST.keys())}

"""
Description - Object used for the simulation to interact with the environment. The agent passes in actions and those 
              actions take effect in this object.
Inputs      - pool_obj: Object pointer to the pool
                Pool object pointer used for refreshing shops and generating shop vectors.
              observation_obj: Object pointer to a Game_observation object
                Used for generating shop_vector and other player vectors on pass options.
"""


class Step_Function:
    def __init__(self, pool_obj, observation_objs):
        self.pool_obj = pool_obj
        self.shops = {"player_" + str(player_id): self.pool_obj.sample(None, 5) for player_id in
                      range(config.NUM_PLAYERS)}
        self.observation_objs = observation_objs

    """
    Description - Method used for generating a new shop for a given player
    Inputs      - player: Player object
                    Any alive player.
    """
    def _update_shop_elems(self, player):
        """Update player.shop_elems from player.shop (used by batch_shop)."""
        shop_elems = np.ones(5) * -1
        for i, champ_name in enumerate(getattr(player, 'shop', [])):
            if champ_name == " ":
                continue
            if champ_name.endswith("_c"):
                parts = champ_name.split('_')
                champ_name = parts[0] if len(parts) >= 3 and parts[-1] == 'c' else champ_name[:-2]
            shop_elems[i] = COST_INDEX.get(champ_name, -1)
        player.shop_elems = shop_elems

    def generate_shop(self, key, player):
        self.shops[key] = self.pool_obj.sample(player, 5)
        player.shop = self.shops[key]
        self._update_shop_elems(player)


    """
    Description - Method used for generating a new shop for all players
    Inputs      - players: Dictionary of player objects
                    All of the players in the game. Currently both alive or dead. Used at the start of turn.
    """
    def generate_shops(self, players):
        for player_id, player in players.items():
            if player:
                self.shops[player_id] = self.pool_obj.sample(player, 5)
                player.shop = self.shops[player_id]
                self._update_shop_elems(player)

    """
    Description - Calculates the 2 dimensional position in the board, from the 1 dimensional position on the list
    Inputs      - dcord: Int
                    For example, 27 -> 6 for x and 3 for y
    Outputs     - x: Int
                    x_coord
                  y: Int
                    y_coord
    """
    def dcord_to_2dcord(self, dcord):
        x = dcord % 7
        y = (dcord - x) // 7
        return x, y

    """
    Description - Method for taking an action in the environment when using a 2d action type. 
    Inputs      - action: List
                    Action in the form of 55d array. First 5 for decision. Next 28 for board. Next 9 for bench.
                    Position 43 for selling a champion, rest for item movements
                  player: Player Object
                    player whose turn it currently is. The None check is more of a safety. It should never be None.
                  players: Dictionary of Players
                    A dictionary containing all of the players, used when updating observation with other player info.
                  key: String
                    The key associated with the player. for example, "player_0"
                  game_observations: Dictionary of Game_Observations
                    Used for updating the observation after pass and shop actions.
    """
    def batch_2d_controller(self, action, player, players, key, game_observations):
        # single_step_action_controller took 0.0009961128234863281 seconds to finish
        if player:
            # Handle both array/list and scalar actions for robustness
            if isinstance(action, (int, np.integer)) or (hasattr(action, 'ndim') and action.ndim == 0):
                # If scalar, we might be in a different action space mode
                # but for now let's just avoid crashing and treat it as a pass or single-param action
                action_selector = int(action)
                param1 = 0
                param2 = 0
            elif hasattr(action, '__getitem__') and hasattr(action, '__len__') and len(action) >= 3:
                action_selector = action[0]
                param1 = action[1]
                param2 = action[2]
            else:
                # Fallback for unexpected action formats
                action_selector = 0
                param1 = 0
                param2 = 0

            # action format = 0:7 (action_selector),
            # 7:44 (champ_loc_target), 44:81 (item_loc_target)
            
            # game_observations[key].generate_other_player_vectors(player, players)
            if action_selector == 0:
                player.print(f"pass action")
            elif action_selector == 2:
                # Buy from shop
                champ_shop_target = param1
                self.batch_shop(champ_shop_target, player, game_observations[key], key)
            elif action_selector == 1:
                target_1 = param1
                target_2 = param2
                # Macro action: target_1 == 0 and target_2 == 0 triggers AlphaStar Case B learnable spatial heatmap positioning
                if target_1 == 0 and target_2 == 0:
                    spatial_assignment = None
                    agent = getattr(player, "agent", None)
                    model = getattr(player, "model", None)
                    if model is None and agent is not None:
                        model = getattr(agent, "model", None)
                    if model is not None and hasattr(model, "predict_spatial_assignment"):
                        hs = getattr(player, "last_hidden_state", None)
                        if hs is not None:
                            active_slots = [
                                idx for idx in range(28) if player.board[idx % 7][idx // 7]
                            ] + [
                                28 + i for i in range(len(player.bench)) if player.bench[i]
                            ]
                            noise_temp = 0.8 if getattr(agent, "training", False) else 0.0
                            spatial_assignment = model.predict_spatial_assignment(
                                hs, active_slots, player.max_units, noise_temperature=noise_temp
                            )
                    player.auto_position_board(spatial_assignment)
                else:
                    # Atomic swap/move for manual UI clicks and external agents
                    swap_loc_from = min(target_1, target_2)
                    swap_loc_to = max(target_1, target_2)
                    if swap_loc_from < 28:
                        if swap_loc_to < 28:
                            x1, y1 = self.dcord_to_2dcord(swap_loc_from)
                            x2, y2 = self.dcord_to_2dcord(swap_loc_to)
                            if player.board[x1][y1]:
                                player.move_board_to_board(x1, y1, x2, y2)
                            elif player.board[x2][y2]:
                                player.move_board_to_board(x2, y2, x1, y1)
                        else:
                            x1, y1 = self.dcord_to_2dcord(swap_loc_from)
                            bench_loc = swap_loc_to - 28
                            if 0 <= bench_loc < 9 and player.bench[bench_loc]:
                                player.move_bench_to_board(bench_loc, x1, y1)
                            else:
                                player.move_board_to_bench(x1, y1)
                        # game_observations[key].generate_game_comps_vector()
            elif action_selector == 6:
                target_1 = param1
                target_2 = param2
                # AlphaStar Case B: target_1 == 0 and target_2 == 0 triggers one-shot item heatmap equipping
                if target_1 == 0 and target_2 == 0:
                    item_assignment = None
                    agent = getattr(player, "agent", None)
                    model = getattr(player, "model", None)
                    if model is None and agent is not None:
                        model = getattr(agent, "model", None)
                    if model is not None and hasattr(model, "predict_item_assignment"):
                        hs = getattr(player, "last_hidden_state", None)
                        if hs is not None:
                            active_items = [i for i in range(len(player.item_bench)) if player.item_bench[i]]
                            active_champs = [
                                idx for idx in range(28) if player.board[idx % 7][idx // 7]
                            ] + [
                                28 + i for i in range(len(player.bench)) if player.bench[i]
                            ]
                            noise_temp = 0.8 if getattr(agent, "training", False) else 0.0
                            item_assignment = model.predict_item_assignment(
                                hs, active_items, active_champs, noise_temperature=noise_temp
                            )
                    player.auto_equip_items(item_assignment)
                else:
                    # Atomic manual equip for UI clicks and external agents
                    item_selector = param1 % 10
                    move_loc = param2
                    if move_loc >= 28:
                        move_loc -= 28
                        player.move_item_to_bench(item_selector, move_loc)
                    else:
                        x, y = self.dcord_to_2dcord(move_loc)
                        player.move_item_to_board(item_selector, x, y)
            elif action_selector == 3:
                # Sell Champ
                target_1 = param1
                if target_1 < 28:
                    x, y = self.dcord_to_2dcord(target_1)
                    if player.board[x][y]:
                        player.sell_champion(player.board[x][y], field=True)
                else:
                    player.sell_from_bench(target_1 - 28)
            elif action_selector == 5:
                # Buy EXP (param1 == 1: macro level to next level; param1 == 2: macro level above 50g interest; else: atomic 4g)
                if param1 == 1:
                    player.buy_exp_to_next_level()
                elif param1 == 2:
                    player.buy_exp_above_interest(threshold=50)
                else:
                    player.buy_exp()
            elif action_selector == 4:
                # Refresh shop
                if player.refresh():
                    self.generate_shop(key, player)

    '''
    Description - Method used for buying a shop. Turns the string in the shop into a champion object to send to the 
                  player class. Also updates the observation.
    '''
    def batch_shop(self, shop_action, player, game_observation, player_id):
        # Direct slot index targeting (0..4, modern contract aligned with action mask)
        if 0 <= shop_action < 5 and self.shops[player_id][shop_action] != " ":
            champ_index = int(shop_action)
        else:
            # Fallback for legacy champion ID lookup
            if shop_action > 58:
                shop_action = int(np.floor(np.random.rand(1, 1) * 59))
            indices = np.where(player.shop_elems == shop_action)[0]
            if len(indices) == 0:
                return
            champ_index = indices[0]

        shop_str = self.shops[player_id][champ_index]
        if not shop_str or shop_str == " ":
            return

        if shop_str.endswith("_c"):
            c_shop = shop_str.split('_')
            chosen_trait = c_shop[1] if len(c_shop) >= 3 else c_shop[0]
            a_champion = champion.champion(c_shop[0], chosen=chosen_trait, itemlist=[])
        else:
            a_champion = champion.champion(shop_str)

        success = player.buy_champion(a_champion)
        if success:
            self.shops[player_id][champ_index] = " "
            player.shop = self.shops[player_id]
            self._update_shop_elems(player)
