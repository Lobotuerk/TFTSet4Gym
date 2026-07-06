import threading


class CombatState:
    def __init__(self):
        self.reset()

    def reset(self):
        # From TFT-121 (champion & champion_functions globals)
        self.blue = []
        self.red = []
        self.que = []
        self.log = []
        self.MILLISECONDS = 0
        self.damage_dealt = []
        self.damage_dealt_teams = {'blue': 0, 'red': 0}
        self.galio_spawned = {'blue': False, 'red': False}

        # From ability.py & active.py globals
        self.kennen_hits = []
        self.lulu_targeted = []
        self.morgana_MR_list = []
        self.riven_counter = []
        self.riven_identifier_list = []
        self.vi_armor_list = []
        self.yone_list = []
        self.yone_checking = False
        self.jhin_shots = []
        self.kalista_targets = []
        self.vayne_targets = []
        self.zed_counter = []

        # From field.py & items.py & origin_class.py (TFT-210 thread safety)
        self.coordinates = [[None] * 7 for _ in range(8)]
        self.bramble_vest_list = []
        self.deathblade_list = []
        self.frozen_heart_list = []
        self.gargoyle_stoneplate_list = []
        self.hextech_gunblade_list = []
        self.ionic_spark_list = []
        self.last_whisper_list = []
        self.statikk_shiv_list = []
        self.titans_resolve_list = []
        self.cultist_stars = {'blue': 0, 'red': 0}
        self.total_health_teams = {'blue': 0, 'red': 0}
        self.galio_spawn_time = {'blue': 0, 'red': 0}
        self.amounts = {
            'cultist': {'blue': 0, 'red': 0},
            'divine': {'blue': 0, 'red': 0},
            'dusk': {'blue': 0, 'red': 0},
            'elderwood': {'blue': 0, 'red': 0},
            'enlightened': {'blue': 0, 'red': 0},
            'exile': {'blue': 0, 'red': 0},
            'ninja': {'blue': 0, 'red': 0},
            'spirit': {'blue': 0, 'red': 0},
            'the_boss': {'blue': 0, 'red': 0},
            'warlord': {'blue': 0, 'red': 0},
            'adept': {'blue': 0, 'red': 0},
            'assassin': {'blue': 0, 'red': 0},
            'brawler': {'blue': 0, 'red': 0},
            'dazzler': {'blue': 0, 'red': 0},
            'duelist': {'blue': 0, 'red': 0},
            'emperor': {'blue': 0, 'red': 0},
            'hunter': {'blue': 0, 'red': 0},
            'keeper': {'blue': 0, 'red': 0},
            'mage': {'blue': 0, 'red': 0},
            'mystic': {'blue': 0, 'red': 0},
            'shade': {'blue': 0, 'red': 0},
            'sharpshooter': {'blue': 0, 'red': 0},
            'vanguard': {'blue': 0, 'red': 0},
            'fortune': {'blue': 0, 'red': 0},
            'moonlight': {'blue': 0, 'red': 0},
            'tormented': {'blue': 0, 'red': 0}
        }
        self.divine_attack_list = []
        self.divine_list = []
        self.elderwood_list = {'blue': 0, 'red': 0}
        self.spirit_list = []
        self.duelist_helper_list = []
        self.shade_helper_list = []


_state = threading.local()


def get_state():
    try:
        return _state.value
    except AttributeError:
        _state.value = CombatState()
        return _state.value


def reset():
    _state.value = CombatState()
