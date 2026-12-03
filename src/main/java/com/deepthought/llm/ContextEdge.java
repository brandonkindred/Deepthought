package com.deepthought.llm;

/**
 * One outgoing {@code PRECEDES} edge as read from the graph: the vector data held between a
 *  source token and a token that followed it within the learning window.
 *
 * {@code offsets[d - 1]} counts how often the target appeared exactly {@code d} positions
 *  after the source. {@code weight} is the distance-decayed total {@code sum(offsets[d - 1] / d)},
 *  and is the source token's vector component at {@code target_index}.
 */
public final class ContextEdge {

	private final String target;
	private final long target_index;
	private final double weight;
	private final long count;
	private final long[] offsets;

	public ContextEdge(String target, long target_index, double weight, long count, long[] offsets) {
		this.target = target;
		this.target_index = target_index;
		this.weight = weight;
		this.count = count;
		this.offsets = offsets == null ? new long[0] : offsets.clone();
	}

	public String getTarget() {
		return target;
	}

	public long getTargetIndex() {
		return target_index;
	}

	public double getWeight() {
		return weight;
	}

	public long getCount() {
		return count;
	}

	/** Count of observations at distance {@code distance} (1-based); zero beyond the stored window. */
	public long countAt(int distance) {
		return distance >= 1 && distance <= offsets.length ? offsets[distance - 1] : 0L;
	}

	public long[] getOffsets() {
		return offsets.clone();
	}
}
