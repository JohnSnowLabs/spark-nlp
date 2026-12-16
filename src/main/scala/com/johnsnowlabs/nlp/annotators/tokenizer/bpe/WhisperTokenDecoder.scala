/*
 * Copyright 2017-2022 John Snow Labs
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.johnsnowlabs.nlp.annotators.tokenizer.bpe

import java.nio.charset.Charset
import scala.collection.mutable.ArrayBuffer

/** Class used by Whisper model to decode tokens. Does not require merges and is therefore
  * omitted.
  *
  * Note that this means this class cannot tokenize strings.
  *
  * @param vocab
  *   Vocabulary of Tokens for decoding
  * @param specialTokens
  *   Special tokens that should be filtered during decoding
  */
class WhisperTokenDecoder(vocab: Map[String, Int], specialTokens: SpecialTokens)
    extends Gpt2Tokenizer(Map.empty, vocab, specialTokens) {

  private val timestampTokenSeconds: Map[Int, Double] = vocab.collect {
    case (token, id) if token.matches("<\\|\\d+\\.\\d\\d\\|>") =>
      id -> token.stripPrefix("<|").stripSuffix("|>").toDouble
  }

  /** Decodes the token ids into strings.
    *
    * Token IDs, that are not in the vocabulary are decoded to an empty string (some token IDs
    * might not be in the vocabulary).
    *
    * @param tokens
    *   Array of token IDs to decode
    * @return
    *   Decoded string
    */
  override def decodeTokens(tokens: Array[Int]): String = {
    val text = tokens
      .map(token => decoderVocab.getOrElse(token, ""))
      .filter(x => !specialTokens.contains(x))
      .mkString("")
    val bytes = text.map(x => unicodeToByteMapping(x.toString)).map(x => x.toByte).toArray
    new String(bytes, Charset.forName("UTF-8"))
  }

  /** Decodes a generation produced with timestamp tokens enabled into a sequence of
    * (startSeconds, endSeconds, text) segments.
    *
    * @param tokens
    *   Array of token IDs to decode
    * @return
    *   Segments as (startSeconds, endSeconds, text) tuples, in generation order
    */
  def decodeTokensWithTimestamps(tokens: Array[Int]): Seq[(Double, Double, String)] = {
    val segments = new ArrayBuffer[(Double, Double, String)]()
    val currentTextTokens = new ArrayBuffer[Int]()
    var segmentStart: Option[Double] = None

    tokens.foreach { token =>
      timestampTokenSeconds.get(token) match {
        case Some(seconds) =>
          segmentStart match {
            case None =>
              segmentStart = Some(seconds)
            case Some(start) =>
              val text = decodeTokens(currentTextTokens.toArray)
              segments += ((start, seconds, text))
              currentTextTokens.clear()
              segmentStart = None
          }
        case None =>
          if (segmentStart.isDefined) currentTextTokens += token
      }
    }

    // Generation can end before the closing timestamp of the last segment arrives (e.g. hitting
    // maxOutputLength). Flush that trailing text instead of silently dropping it; there is no
    // real closing time available, so the segment is reported as zero-duration at its start.
    segmentStart.foreach { start =>
      // Only special tokens (e.g. end of text) after the last timestamp: there is no segment.
      val text = decodeTokens(currentTextTokens.toArray)
      if (text.nonEmpty) segments += ((start, start, text))
    }

    segments.toSeq
  }
}
