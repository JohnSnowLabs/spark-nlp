package com.johnsnowlabs.ml.ai.util.Generation.Logit.LogitProcess

/** Whisper's own rules for decoding with timestamps. Without them the model skips timestamps,
  * leaves segments unclosed or loops over the same sentence.
  *
  *   - `<|notimestamps|>` is never picked
  *   - the text starts with a timestamp, at most one second in
  *   - every segment is closed: after its end comes the start of the next one, or the end of text
  *   - timestamps never go back in time
  *   - when the timestamps together are likelier than any single other token, one is picked
  *
  * @param noTimestampsTokenId
  *   id of `<|notimestamps|>`; every id after it is a timestamp, in steps of 0.02 seconds
  * @param eosTokenId
  *   end of text token; the ids before it are text
  * @param beginIdx
  *   index of the first token after the language and task tokens
  */
class WhisperTimestampLogitProcessor(noTimestampsTokenId: Int, eosTokenId: Int, beginIdx: Int)
    extends LogitProcessor {

  private val firstTimestamp = noTimestampsTokenId + 1
  private val maxInitialTimestamp = firstTimestamp + 50

  override def call(
      inputIds: Seq[Array[Int]],
      scores: Array[Array[Float]],
      currentLength: Int): Array[Array[Float]] =
    if (currentLength < beginIdx) scores
    else
      scores.zip(inputIds).map { case (batchScores, ids) =>
        val out = batchScores.clone()
        def suppress(from: Int, until: Int): Unit =
          (from until math.min(until, out.length)).foreach(out(_) = Float.NegativeInfinity)
        def isTimestamp(id: Int): Boolean = id >= firstTimestamp

        suppress(noTimestampsTokenId, firstTimestamp)
        val generated = ids.drop(beginIdx)
        if (generated.lastOption.contains(eosTokenId)) {
          // Finished, only waiting for the rest of the batch.
          suppress(0, eosTokenId)
          suppress(eosTokenId + 1, out.length)
        } else if (generated.isEmpty) {
          suppress(0, firstTimestamp)
          suppress(maxInitialTimestamp + 1, out.length)
        } else {
          val closesSegment =
            isTimestamp(generated.last) && generated.length > 1 &&
              !isTimestamp(generated(generated.length - 2))
          if (closesSegment) suppress(0, eosTokenId)
          else if (isTimestamp(generated.last)) suppress(firstTimestamp, out.length)
          // The next segment may start right where the last one ended, but must not be empty.
          generated.filter(isTimestamp).lastOption.foreach { last =>
            suppress(firstTimestamp, if (closesSegment) last else last + 1)
          }
        }

        val (other, timestamps) = out.splitAt(firstTimestamp)
        if (timestamps.nonEmpty) {
          val top = timestamps.max
          // log of the summed timestamp probabilities, up to the constant both sides share
          val together = top + math.log(timestamps.map(s => math.exp((s - top).toDouble)).sum)
          if (!top.isNegInfinity && together > other.max) suppress(0, firstTimestamp)
        }
        out
      }
}
