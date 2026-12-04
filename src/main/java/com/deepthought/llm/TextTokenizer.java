package com.deepthought.llm;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Deterministic, dependency-free tokenizer for the graph language model.
 *
 * Text is lower-cased and split into words (letters with inner apostrophes or hyphens),
 *  numbers (with inner separators such as {@code 3.14} or {@code 1,000}) and single
 *  punctuation symbols. Whitespace is dropped. The same text always produces the same
 *  tokens, which keeps vector indexes stable between {@code /learn-llm} and
 *  {@code /chat-llm}.
 */
public final class TextTokenizer {

	/**
	 * Every repetition is possessive ({@code *+}, {@code ++}). Java's regex engine recurses
	 *  once per iteration of a backtracking group repetition, so a single long hyphenated
	 *  word or separator-delimited number would overflow the stack; possessive repetitions
	 *  never backtrack and run iteratively. Tokenization is unchanged, because no
	 *  alternative here ever needs to give characters back.
	 */
	private static final Pattern TOKEN_PATTERN = Pattern.compile(
			"\\p{L}[\\p{L}\\p{M}\\p{N}]*+(?:['’\\-][\\p{L}\\p{M}\\p{N}]++)*+"
			+ "|\\p{N}++(?:[.,]\\p{N}++)*+"
			+ "|[^\\s\\p{L}\\p{N}]");

	/** Tokens that attach to the token before them when text is rebuilt. */
	private static final String NO_SPACE_BEFORE = ".,!?;:%)]}’\"'";

	/** Tokens that attach to the token after them when text is rebuilt. */
	private static final String NO_SPACE_AFTER = "([{$#";

	private TextTokenizer() {}

	/**
	 * Splits {@code text} into lower-cased tokens. Returns an empty list for {@code null}
	 *  or blank text.
	 */
	public static List<String> tokenize(String text) {
		List<String> tokens = new ArrayList<>();
		if (text == null) {
			return tokens;
		}
		Matcher matcher = TOKEN_PATTERN.matcher(text.toLowerCase(Locale.ROOT).replace('’', '\''));
		while (matcher.find()) {
			tokens.add(matcher.group());
		}
		return tokens;
	}

	/**
	 * Rebuilds readable text from tokens: tokens are joined with single spaces, except that
	 *  closing punctuation attaches to the token before it and opening brackets attach to
	 *  the token after them.
	 */
	public static String detokenize(List<String> tokens) {
		StringBuilder text = new StringBuilder();
		String previous = null;
		for (String token : tokens) {
			boolean attach = previous == null
					|| (token.length() == 1 && NO_SPACE_BEFORE.indexOf(token.charAt(0)) >= 0)
					|| (previous.length() == 1 && NO_SPACE_AFTER.indexOf(previous.charAt(0)) >= 0);
			if (!attach) {
				text.append(' ');
			}
			text.append(token);
			previous = token;
		}
		return text.toString();
	}
}
