package com.johnsnowlabs.ml.ai.util.Generation.Logit.LogitProcess

import com.johnsnowlabs.ml.ai.Whisper
import com.johnsnowlabs.tags.FastTest
import org.scalatest.flatspec.AnyFlatSpec

class LogitProcessorTest extends AnyFlatSpec {

  "SuppressLogitProcessor" should "process correctly" taggedAs FastTest in {
    val vocabSize = 3
    val scoresBatches: Array[Array[Float]] = Array(Array.fill(vocabSize)(1.0f))

    // Always suppress
    val suppressedTokenIdx = 0
    val suppressLogitProcessor = new SuppressLogitProcessor(Array(suppressedTokenIdx))

    val processedScores =
      suppressLogitProcessor.call(Seq.empty, scoresBatches, scoresBatches.head.length).head

    assert(processedScores(suppressedTokenIdx) == Float.NegativeInfinity)
  }

  "SuppressLogitProcessor" should "process correctly if beginning token ids specified" taggedAs FastTest in {
    val vocabSize = 3
    val scoresBatches: Array[Array[Float]] = Array(Array.fill(vocabSize)(1.0f))

    // Only Suppress at beginning
    val firstGeneratedIdx =
      Some(1) // Assume we started with only a bos token and no other forced tokens
    val suppressedTokenIdx = 0
    val suppressLogitProcessor =
      new SuppressLogitProcessor(Array(suppressedTokenIdx), firstGeneratedIdx)

    val processedScores =
      suppressLogitProcessor.call(Seq.empty, scoresBatches, firstGeneratedIdx.get).head

    assert(processedScores(suppressedTokenIdx) == Float.NegativeInfinity)

    // Assume we already more tokens
    val processedScoresAfter =
      suppressLogitProcessor.call(Seq.empty, scoresBatches, firstGeneratedIdx.get + 1).head

    assert(processedScoresAfter(suppressedTokenIdx) == 1.0f)
  }

  "ForceTokenLogitProcessor" should "process correctly" taggedAs FastTest in {
    val taskTokenId = 1 // Example token id for setting the task

    val forcedIdx = 1
    val forcedTokenIds = Array((forcedIdx, taskTokenId))

    val vocabSize = 2
    val scoresBatches: Array[Array[Float]] = Array(Array.fill(vocabSize)(0.5f))

    val forceTokenLogitProcessor = new ForcedTokenLogitProcessor(forcedTokenIds)

    val forcedScores = forceTokenLogitProcessor.call(Seq.empty, scoresBatches, 1).head

    assert(forcedScores(taskTokenId) == Float.PositiveInfinity)
    assert(forcedScores(0) == 0)

    // Multiple forced tokens for same index, should force token idx 0
    val forceTokenLogitProcessorMultiple =
      new ForcedTokenLogitProcessor(forcedTokenIds :+ (forcedIdx, 0))

    val forcedScoresMultiple =
      forceTokenLogitProcessorMultiple.call(Seq.empty, scoresBatches, 1).head

    assert(forcedScoresMultiple(0) == Float.PositiveInfinity)
    assert(forcedScoresMultiple(1) == 0)
  }

  "MinlengthLogitProcessor" should "process correctly" taggedAs FastTest in {

    val vocabSize = 32
    val scoresBatches: Array[Array[Float]] = Array(Array.fill(vocabSize)(1.0f))

    val minLength = 2
    val minLengthLogitProcessor = new MinLengthLogitProcessor(
      eosTokenId = vocabSize - 1,
      minLength = minLength,
      vocabSize = vocabSize)

    // if the min length is not reached, the eos token should be suppressed
    val processedScores =
      minLengthLogitProcessor.call(Seq.empty, scoresBatches, minLength - 1).head

    assert(processedScores(vocabSize - 1) == Float.NegativeInfinity)

    // if the min length is reached, the eos token should not be suppressed
    val processedScoresAfter =
      minLengthLogitProcessor.call(Seq.empty, scoresBatches, minLength).head

    assert(processedScoresAfter(vocabSize - 1) == 1.0f)
  }

  "NoRepeatNgramsLogitProcessor" should "ban the token that previously followed a repeated bigram prefix" taggedAs FastTest in {
    val inputIds = Seq(Array(1, 2, 3, 1, 2))
    val vocabSize = 5
    val scores = Array(Array.fill(vocabSize)(1.0f))
    val processor = new NoRepeatNgramsLogitProcessor(noRepeatNgramSize = 2, vocabSize = vocabSize)

    val result = processor.call(inputIds, scores, currentLength = inputIds.head.length)
    println(s"[NoRepeatNgrams debug] result=${result.head.toSeq}")
    assert(
      result.head(3) == Float.NegativeInfinity,
      s"token 3 (which followed the bigram (1,2) before) should be banned, got scores=${result.head.toSeq}")
  }

  "RepetitionPenaltyLogitProcessor" should "divide a positive previously-seen token's logit by the penalty and multiply a negative one" taggedAs FastTest in {
    val inputIds = Seq(Array(0, 1))
    val scores = Array(Array(2.0f, -1.0f, 3.0f))
    val processor = new RepetitionPenaltyLogitProcessor(penalty = 2.0)

    val result = processor.call(inputIds, scores, currentLength = 2)
    println(s"[RepetitionPenalty debug] result=${result.head.toSeq}")
    assert(result.head(0) == 1.0f, s"expected 2.0/2.0=1.0, got ${result.head(0)}")
    assert(result.head(1) == -2.0f, s"expected -1.0*2.0=-2.0, got ${result.head(1)}")
    assert(
      result.head(2) == 3.0f,
      s"token 2 never appeared - must be untouched, got ${result.head(2)}")
  }

  it should "penalise each row of a batch for its own tokens" taggedAs FastTest in {
    val processor = new RepetitionPenaltyLogitProcessor(penalty = 2.0)
    val result = processor.call(
      Seq(Array(0), Array(1)),
      Array(Array(2.0f, 4.0f), Array(2.0f, 4.0f)),
      currentLength = 1)
    assert(result.map(_.toSeq).toSeq == Seq(Seq(1.0f, 4.0f), Seq(2.0f, 2.0f)))
  }

  it should "leave scores untouched when the penalty is exactly 1.0 (no-op)" taggedAs FastTest in {
    val inputIds = Seq(Array(0, 1))
    val scores = Array(Array(2.0f, -1.0f, 3.0f))
    val processor = new RepetitionPenaltyLogitProcessor(penalty = 1.0)

    val result = processor.call(inputIds, scores, currentLength = 2)
    assert(result.head.toSeq == Seq(2.0f, -1.0f, 3.0f))
  }

  "Whisper.nextTokens" should "keep a finished row finished, whatever the scores say" taggedAs FastTest in {
    val scores = Array(0f, 9f, Float.NegativeInfinity)
    val next = Whisper.nextTokens(Array(Array(0, 2), Array(0, 1)), Array(scores, scores), 2)
    assert(next.toSeq == Seq(2, 1))
  }

  "WhisperTimestampLogitProcessor" should "follow Whisper's rules for timestamps" taggedAs FastTest in {
    // 0-9 text, 10 end of text, 11 <|notimestamps|>, 12 and up timestamps; one forced token
    val processor = new WhisperTimestampLogitProcessor(11, 10, beginIdx = 1)
    def allowed(generated: Int*): Seq[Int] = {
      // Text and end of text are likelier than the timestamps, so only the rules can take it away.
      val scores = Array.tabulate(100)(i => if (i <= 10) 9f else 0f)
      val ids = 99 +: generated.toArray
      val out = processor.call(Seq(ids), Array(scores), ids.length).head
      out.indices.filterNot(out(_).isNegInfinity)
    }
    val text = 0 to 9
    assert(allowed() == (12 to 62), "starts with a timestamp of at most one second")
    assert(allowed(12) == text :+ 10, "text follows an opening timestamp")
    assert(allowed(12, 5) == (text :+ 10) ++ (13 to 99), "a segment can't be empty")
    assert(allowed(12, 5, 20) == 10 +: (20 to 99), "a closed segment is followed by the next one")
    assert(allowed(12, 5, 20, 20) == text :+ 10)
    assert(allowed(12, 5, 20, 20, 5) == (text :+ 10) ++ (21 to 99), "time never goes back")

    val even = processor.call(Seq(Array(99, 12, 5)), Array(Array.fill(100)(0f)), 3).head
    assert(even.take(12).forall(_.isNegInfinity), "likelier together than any single text token")
  }
}
