import unittest

from tools.v6_probe_protocol import complete_counts, probe_seeds


class ProbeProtocolTest(unittest.TestCase):
    def test_all_preplanned_rows_including_early_failures_are_counted(self):
        rows=[{"band":i,"interval":j,"pair_id":j*3+i,"course_success":i>0,"failed_before_push":i==0}
              for i in range(3) for j in range(3)]
        counts,n=complete_counts(rows,1,False)
        self.assertEqual(n,1)
        self.assertEqual(counts,[[0,0,0],[1,1,1],[1,1,1]])
        with self.assertRaises(ValueError):
            complete_counts(rows[:-1],1,False)
        with self.assertRaises(ValueError):
            complete_counts(rows+[rows[0]],1,False)

    def test_round_seeds_are_paired_and_nonoverlapping(self):
        first=probe_seeds(11,9022,0)
        self.assertEqual(first,probe_seeds(11,9022,0))
        self.assertEqual(len(set(first)),9)
        self.assertFalse(set(first)&set(probe_seeds(11,9022,100)))


if __name__ == "__main__":
    unittest.main()
