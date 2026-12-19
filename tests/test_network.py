def test_edges_are_unique_and_sorted(star):
    star.traverses.append([2, 0, 1])
    assert star.edges() == [(0, 1), (0, 2), (0, 3)]
