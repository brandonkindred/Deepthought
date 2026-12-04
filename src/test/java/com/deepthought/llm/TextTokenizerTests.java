package com.deepthought.llm;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import java.util.Arrays;

import org.testng.annotations.Test;

@Test(groups = "Regression")
public class TextTokenizerTests {

	@Test
	public void splitsWordsAndPunctuationAndLowercases() {
		assertEquals(TextTokenizer.tokenize("The Cat sat, on the mat!"),
				Arrays.asList("the", "cat", "sat", ",", "on", "the", "mat", "!"));
	}

	@Test
	public void keepsContractionsHyphenationAndNumbersWhole() {
		assertEquals(TextTokenizer.tokenize("Don’t re-run 3.14 or 1,000 items"),
				Arrays.asList("don't", "re-run", "3.14", "or", "1,000", "items"));
	}

	@Test
	public void handlesVeryLongCompoundTokensWithoutStackOverflow() {
		StringBuilder word = new StringBuilder("a");
		StringBuilder number = new StringBuilder("1");
		for (int i = 0; i < 200_000; i++) {
			word.append("-a");
			number.append(",1");
		}

		assertEquals(TextTokenizer.tokenize(word.toString()).size(), 1);
		assertEquals(TextTokenizer.tokenize(number.toString()).size(), 1);
	}

	@Test
	public void trailingSeparatorIsItsOwnToken() {
		assertEquals(TextTokenizer.tokenize("x- 3."), Arrays.asList("x", "-", "3", "."));
	}

	@Test
	public void returnsEmptyListForNullOrBlank() {
		assertTrue(TextTokenizer.tokenize(null).isEmpty());
		assertTrue(TextTokenizer.tokenize("   \n\t").isEmpty());
	}

	@Test
	public void detokenizeAttachesPunctuation() {
		assertEquals(TextTokenizer.detokenize(Arrays.asList("hello", ",", "world", "(", "again", ")", ".")),
				"hello, world (again).");
	}
}
