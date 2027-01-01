package com.johnsnowlabs.nlp.annotators.tokenizer.bpe

import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class WhisperTokenDecoderTimestampsTest extends AnyFlatSpec {

  // Printable-ASCII single/multi-char "tokens" round-trip byte-identically through GPT2's
  // byte<->unicode mapping, so plain strings work as fake vocab entries here.
  private val eos = "<|endoftext|>"
  private val vocab: Map[String, Int] = Map(
    eos -> 999,
    "Hi" -> 1,
    "there" -> 2,
    "<|0.00|>" -> 10,
    "<|2.50|>" -> 11,
    "<|5.00|>" -> 12,
    "<|7.50|>" -> 13)

  private val specialTokens = SpecialTokens(
    vocab,
    startTokenId = 999,
    endTokenId = 999,
    unkTokenId = 999,
    maskTokenId = 999,
    padTokenId = 999,
    additionalTokenIds = Array())

  private val decoder = new WhisperTokenDecoder(vocab, specialTokens)

  "decodeTokensWithTimestamps" should "pair consecutive timestamp tokens into (start,end,text) segments" taggedAs FastTest in {
    // Standard Whisper timestamp layout: <ts> text... <ts> <ts> text... <ts>
    val tokens = Array(10, 1, 11, 11, 2, 12)
    val segments = decoder.decodeTokensWithTimestamps(tokens)
    assert(segments == Seq((0.00, 2.50, "Hi"), (2.50, 5.00, "there")), s"got $segments")
  }

  it should "return no segments when there are no timestamp tokens at all" taggedAs FastTest in {
    val tokens = Array(1, 2)
    val segments = decoder.decodeTokensWithTimestamps(tokens)
    assert(
      segments.isEmpty,
      s"text with no timestamp tokens should yield no segments, got $segments")
  }

  it should "flush a final unclosed segment (odd number of timestamp tokens) at zero duration" taggedAs FastTest in {
    // Only one timestamp token opens a segment that's never closed (e.g. generation hit
    // maxOutputLength). Its text must still be surfaced rather than dropped; since there's no
    // real closing time, the segment is reported as zero-duration at its start.
    val tokens = Array(10, 1, 2)
    val segments = decoder.decodeTokensWithTimestamps(tokens)
    assert(segments == Seq((0.00, 0.00, "Hithere")), s"got $segments")
  }

  it should "return an empty-text segment for two back-to-back timestamps with nothing between" taggedAs FastTest in {
    val tokens = Array(10, 11)
    val segments = decoder.decodeTokensWithTimestamps(tokens)
    assert(segments == Seq((0.00, 2.50, "")), s"got $segments")
  }

  it should "handle three or more consecutive segments" taggedAs FastTest in {
    val tokens = Array(10, 1, 11, 11, 2, 12, 12, 1, 13)
    val segments = decoder.decodeTokensWithTimestamps(tokens)
    assert(
      segments == Seq((0.00, 2.50, "Hi"), (2.50, 5.00, "there"), (5.00, 7.50, "Hi")),
      s"got $segments")
  }
}
