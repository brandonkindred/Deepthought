package com.deepthought.llm;

/**
 * Increment to apply to the {@code PRECEDES} edge from {@code source} to {@code target}:
 *  observation counts per distance, aggregated over one piece of learned text.
 */
public final class EdgeUpdate {

	private final String source;
	private final String target;
	private final long[] offsets;

	public EdgeUpdate(String source, String target, long[] offsets) {
		this.source = source;
		this.target = target;
		this.offsets = offsets.clone();
	}

	public String getSource() {
		return source;
	}

	public String getTarget() {
		return target;
	}

	/** {@code offsets[d - 1]} is the number of new observations at distance {@code d}. */
	public long[] getOffsets() {
		return offsets.clone();
	}

	public long count() {
		long total = 0L;
		for (long c : offsets) {
			total += c;
		}
		return total;
	}

	/** Distance-decayed weight increment: {@code sum(offsets[d - 1] / d)}. */
	public double weight() {
		double total = 0.0;
		for (int i = 0; i < offsets.length; i++) {
			total += offsets[i] / (double) (i + 1);
		}
		return total;
	}
}
