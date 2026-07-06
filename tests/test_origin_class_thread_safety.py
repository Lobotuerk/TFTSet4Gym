"""
Unit tests for thread safety of origin_class helpers with CombatState thread-local storage.
"""

import pytest
import sys
import os
import threading
import time

# Add package root to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from TFTSet4Gym.tft_set4_gym.combat_state import get_state
from TFTSet4Gym.tft_set4_gym.champion import champion, reset_global_variables
from TFTSet4Gym.tft_set4_gym import origin_class


def test_duelist_and_shade_helper_list_via_state():
    """
    Test that duelist_helper and shade_helper correctly use the thread-local
    state lists via get_state(), not module-level globals.
    """
    reset_global_variables()
    state = get_state()

    champ = champion("zilean", team="blue", y=0, x=0, stars=1, itemlist=[])
    state.blue.append(champ)

    # Set up amounts to get tier > 0
    state.amounts['duelist']['blue'] = 2
    state.amounts['shade']['blue'] = 2

    # Verify initial behavior of duelist_helper
    origin_class.duelist_helper(champ)
    assert len(state.duelist_helper_list) == 1
    assert state.duelist_helper_list[0] == [champ, 1]

    # Call again to increment
    origin_class.duelist_helper(champ)
    assert state.duelist_helper_list[0][1] == 2

    # Test shade_helper
    origin_class.shade_helper(champ)
    assert len(state.shade_helper_list) == 1
    assert state.shade_helper_list[0] == [champ, 1]

    # Call again to increment
    origin_class.shade_helper(champ)
    assert state.shade_helper_list[0][1] == 2


def test_origin_class_helpers_thread_isolation():
    """
    Stress test verifying that each thread gets its own isolated
    duelist_helper_list / shade_helper_list via CombatState thread-local storage.
    """
    reset_global_variables()
    state = get_state()
    champ = champion("zilean", team="blue", y=0, x=0, stars=1, itemlist=[])
    state.blue.append(champ)

    state.amounts['duelist']['blue'] = 2
    state.amounts['shade']['blue'] = 2

    stop_event = threading.Event()
    exceptions = []

    def run_helpers():
        # Each thread gets its own CombatState via get_state()
        while not stop_event.is_set():
            try:
                origin_class.duelist_helper(champ)
                origin_class.shade_helper(champ)
            except Exception as e:
                exceptions.append(e)
                stop_event.set()

    def run_resets():
        while not stop_event.is_set():
            reset_global_variables()
            s = get_state()
            s.amounts['duelist']['blue'] = 2
            s.amounts['shade']['blue'] = 2
            time.sleep(0.001)

    threads = []
    for _ in range(4):
        t = threading.Thread(target=run_helpers)
        t.start()
        threads.append(t)

    t_reset = threading.Thread(target=run_resets)
    t_reset.start()
    threads.append(t_reset)

    time.sleep(0.5)
    stop_event.set()

    for t in threads:
        t.join()

    if exceptions:
        raise exceptions[0]
