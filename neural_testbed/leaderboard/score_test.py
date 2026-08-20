# pylint: disable=g-bad-file-header
# Copyright 2021 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Tests for neural_testbed.leaderboard.score."""

from absl.testing import absltest
from neural_testbed.leaderboard import score
import pandas as pd


def _make_agent(name: str) -> score.AgentData:
  """Returns a minimal AgentData with a single problem_id."""
  df = pd.DataFrame({
      'agent_name': [name],
      'problem_id': ['classification_2d/0'],
      'kl_estimate': [0.5],
  })
  return score.AgentData(df=df, name=name)


class CombineLeaderboardsTest(absltest.TestCase):

  def test_duplicate_agent_raises_value_error(self):
    """Combining leaderboards with the same agent name must raise."""
    board1 = score.LeaderboardData([_make_agent('dup_agent')], ['sweep_col'])
    board2 = score.LeaderboardData([_make_agent('dup_agent')], ['sweep_col'])
    with self.assertRaises(ValueError):
      score.combine_leaderboards([board1, board2])

  def test_distinct_agents_are_combined(self):
    """Combining leaderboards with distinct agent names succeeds."""
    board1 = score.LeaderboardData([_make_agent('agent_a')], ['col_a'])
    board2 = score.LeaderboardData([_make_agent('agent_b')], ['col_b'])
    combined = score.combine_leaderboards([board1, board2])
    self.assertLen(combined.agents, 2)
    self.assertCountEqual(
        [agent.name for agent in combined.agents], ['agent_a', 'agent_b'])
    self.assertCountEqual(combined.sweep_vars, ['col_a', 'col_b'])
    # Both agents' rows should be present in the joined dataframe.
    self.assertLen(combined.df, 2)


if __name__ == '__main__':
  absltest.main()
