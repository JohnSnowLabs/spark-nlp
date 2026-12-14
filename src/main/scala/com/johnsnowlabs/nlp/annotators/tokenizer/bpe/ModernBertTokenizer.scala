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

import com.johnsnowlabs.nlp.annotators.common.{IndexedToken, TokenPiece}

import java.nio.charset.Charset
import java.text.Normalizer
import scala.collection.mutable
import scala.collection.mutable.ListBuffer
import scala.util.matching.Regex

class ModernBertTokenizer(
    merges: Map[(String, String), Int],
    vocab: Map[String, Int],
    specialTokens: SpecialTokens,
    padWithSequenceTokens: Boolean = true,
    prependString: String = "",
    addPrefixSpaceToSentence: Boolean = false,
    alwaysAddPrefix: Boolean = true,
    splitPatternRegex: Regex =
      raw"""(?i)(?:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""".r)
    extends BpeTokenizer(
      merges,
      vocab,
      specialTokens,
      padWithSequenceTokens,
      addPrefixSpaceToSentence,
      alwaysAddPrefix) {

  protected val bytesToUnicodeMapping: Map[Int, String] = {
    val bytes: ListBuffer[Int] =
      ListBuffer.range('!', '~' + 1) ++ ListBuffer.range('¡', '¬' + 1) ++ ListBuffer
        .range('®', 'ÿ' + 1)
    val characters: ListBuffer[Int] = bytes.clone
    var n = 0
    for (b <- 0 to 256) {
      if (!bytes.contains(b)) {
        bytes += b
        characters += (256 + n)
        n += 1
      }
    }
    (bytes zip characters.map(_.toChar.toString)).toMap
  }

  override val prefixForPieceId: Option[String] =
    if (prependString.nonEmpty) Some(prependString) else None

  protected val decoderVocab: Map[Int, String] = vocab.map(x => (x._2, x._1))

  protected val unicodeToByteMapping: Map[String, Int] =
    bytesToUnicodeMapping.map(x => (x._2, x._1))

  /** Converts a raw string token to its byte-level unicode representation. Optionally prepends a
    * space (which maps to 'Ġ') before encoding,
    */
  override def preProcessTokenForBpe(token: String): String = {
    token
      .getBytes("UTF-8")
      .map { b => if (b < 0) 256 + b else b }
      .foldLeft("")(_ + bytesToUnicodeMapping(_))
  }

  /** Encode a token using byte-level BPE. If the token starts with a space (prepended by the
    * caller to signal word-boundary), that space is byte-encoded to 'Ġ' and included in the BPE
    * run The leading space is then stripped from the stored wordpiece for offset alignment.
    */
  override protected def bpe(indToken: IndexedToken): Array[TokenPiece] = {
    val hasPrefixSpace = indToken.token.startsWith(" ")
    try {
      val processedToken = preProcessTokenForBpe(indToken.token)

      var word: Array[String] = processedToken.map(_.toString).toArray
      val pairs = getBytePairs(word)
      if (pairs.isEmpty) word = Array(processedToken)
      else word = performMerges(word, pairs)

      // For a token with a synthetic leading space the first BPE piece starts with 'Ġ';
      // we strip it for the wordpiece text and adjust the offset accordingly.
      var currentIndex = indToken.begin
      var firstPiece = true
      word.map { subWord =>
        val isWordStart = firstPiece
        firstPiece = false

        val origSubWord =
          if (isWordStart && hasPrefixSpace && subWord.startsWith("\u0120"))
            subWord.substring(1) // strip the synthetic Ġ from stored wordpiece
          else subWord

        // Decode back through unicodeToByteMapping to get the length in original chars
        val origBytes = origSubWord.map(c => unicodeToByteMapping(c.toString).toByte).toArray
        val origLen = new String(origBytes, Charset.forName("UTF-8")).length
        val startIndex = currentIndex
        currentIndex = startIndex + origLen

        // Vocab lookup uses the full BPE piece (including Ġ)
        val subWordId = vocab.getOrElse(subWord, specialTokens.unk.id)
        TokenPiece(
          origSubWord,
          indToken.token.trim(),
          subWordId,
          isWordStart,
          startIndex,
          currentIndex - 1)
      }
    } catch {
      case _: java.util.NoSuchElementException =>
        Array(
          TokenPiece(
            indToken.token,
            indToken.token,
            specialTokens.unk.id,
            isWordStart = true,
            indToken.begin,
            indToken.end))
    }
  }

  /** Split pattern of the HuggingFace `ByteLevel` pre-tokenizer (`use_regex = true`), which is
    * what ModernBERT's `tokenizer.json` declares. `(?U)` makes `\s` match Unicode white space
    * like the original implementation.
    */
  protected val byteLevelPattern: Regex =
    raw"""(?U)'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""".r

  /** Matches the special and added tokens of the vocabulary. Longer tokens come first, so that
    * the longest token wins when several of them start at the same position.
    */
  protected lazy val addedTokenPattern: Regex =
    specialTokens.allTokens.toArray
      .map(_.content)
      .sortBy(content => (-content.length, content))
      .map(java.util.regex.Pattern.quote)
      .mkString("|")
      .r

  /** Parts of a word (see `encodeWord`) with more characters than this are merged by
    * `mergeLongWord`, shorter ones by `performMerges` like everywhere else.
    */
  protected val longPartLength: Int = 256

  /** Does the BPE merges for a long sequence of symbols.
    *
    * `performMerges` looks at every pair of the word again after each merge. That is fine for
    * words, but takes minutes for a single token of some ten thousand characters, for example a
    * base64 attachment inside a text. Here the pairs that can be merged wait in a queue, ordered
    * by rank and then by position, and a merge only adds the two pairs it creates, which is how
    * the HuggingFace implementation works. For the merges of a trained vocabulary both give the
    * same pieces.
    *
    * @param symbols
    *   The word as single symbols
    * @return
    *   The merged pieces
    */
  protected def mergeLongWord(symbols: Array[String]): Array[String] = {
    val word = symbols.clone()
    // the symbols form a linked list, a merged away symbol is null
    val previous = Array.tabulate(word.length)(index => index - 1)
    val next =
      Array.tabulate(word.length)(index => if (index + 1 < word.length) index + 1 else -1)
    // (rank, position of the first symbol, merged symbol)
    val queue = mutable.PriorityQueue.empty[(Int, Int, String)](
      Ordering.by[(Int, Int, String), (Int, Int)](entry => (entry._1, entry._2)).reverse)

    def enqueue(position: Int): Unit =
      if (position >= 0 && next(position) >= 0) {
        val (first, second) = (word(position), word(next(position)))
        bpeRanks
          .get((first, second))
          .foreach(rank => queue.enqueue((rank, position, first + second)))
      }

    word.indices.foreach(enqueue)
    while (queue.nonEmpty) {
      val (_, position, merged) = queue.dequeue()
      val following = if (word(position) == null) -1 else next(position)
      // an entry is outdated if one of its two symbols was merged in the meantime
      val isCurrent = following >= 0 && bpeRanks.contains((word(position), word(following))) &&
        word(position) + word(following) == merged
      if (isCurrent) {
        word(position) = merged
        word(following) = null
        next(position) = next(following)
        if (next(position) >= 0) previous(next(position)) = position
        enqueue(previous(position))
        enqueue(position)
      }
    }
    word.filter(_ != null)
  }

  /** Encodes a part of a word that is longer than `longPartLength`. Gives the pieces of `bpe`,
    * without its offsets, which `encodeWord` does not use.
    */
  private def bpeLongPart(indToken: IndexedToken): Array[TokenPiece] = {
    val symbols = indToken.token
      .getBytes("UTF-8")
      .map(byte => bytesToUnicodeMapping(byte & 0xff))
    mergeLongWord(symbols).zipWithIndex.map { case (subWord, index) =>
      // like in bpe, the synthetic leading space is not part of the stored wordpiece
      val wordpiece =
        if (index == 0 && indToken.token.startsWith(" ") && subWord.startsWith("\u0120"))
          subWord.substring(1)
        else subWord
      TokenPiece(
        wordpiece,
        indToken.token,
        vocab.getOrElse(subWord, specialTokens.unk.id),
        isWordStart = index == 0,
        indToken.begin,
        indToken.end)
    }
  }

  /** Encodes a single, already tokenized word the way the HuggingFace tokenizer does when it is
    * called with `is_split_into_words=True` and `add_prefix_space=True`: special and added tokens
    * of the vocabulary that occur in the word are mapped to their ids directly. Every remaining
    * part of the word is NFC normalized, prefixed with a space (every word, including the first
    * one of a sentence, and also the part that follows an added token), split with the
    * `ByteLevel` pattern and each of the resulting parts is BPE encoded on its own.
    *
    * Both the NFC normalization and the character classes of the split pattern (`\p{L}`, `\p{N}`,
    * white space) use the Unicode tables of the running JVM. For characters that were added to
    * Unicode, or changed class, after the Unicode version of the JVM (6.2 for Java 8), the result
    * can therefore differ from the HuggingFace tokenizer.
    *
    * All returned pieces carry the indexes of the given token. Only the first piece is marked as
    * word start.
    *
    * A part of more than `longPartLength` characters is merged by `mergeLongWord`, so that a very
    * long token does not take minutes to encode.
    *
    * @param indToken
    *   The word to encode, without a leading space
    * @return
    *   Array of TokenPieces, corresponding to the encoded word
    */
  def encodeWord(indToken: IndexedToken): Array[TokenPiece] = {

    def encodeText(text: String): Array[TokenPiece] = {
      val normalized = Normalizer.normalize(text, Normalizer.Form.NFC)
      val textWithPrefix = if (normalized.startsWith(" ")) normalized else " " + normalized

      byteLevelPattern
        .findAllIn(textWithPrefix)
        .toArray
        .flatMap { part =>
          val partToken = IndexedToken(part, indToken.begin, indToken.end)
          if (part.length > longPartLength) bpeLongPart(partToken) else bpe(partToken)
        }
    }

    def encodeAddedToken(content: String): TokenPiece =
      TokenPiece(
        content,
        indToken.token,
        vocab(content),
        isWordStart = false,
        indToken.begin,
        indToken.end)

    val word = indToken.token
    val pieces = ListBuffer[TokenPiece]()
    var lastEnd = 0
    addedTokenPattern.findAllMatchIn(word).foreach { addedToken =>
      if (addedToken.start > lastEnd)
        pieces ++= encodeText(word.substring(lastEnd, addedToken.start))
      pieces += encodeAddedToken(addedToken.matched)
      lastEnd = addedToken.end
    }
    if (lastEnd < word.length) pieces ++= encodeText(word.substring(lastEnd))

    pieces.toArray.zipWithIndex
      .map { case (piece, index) =>
        piece.copy(
          token = indToken.token,
          isWordStart = index == 0,
          begin = indToken.begin,
          end = indToken.end)
      }
  }

  val splitPattern: Regex = splitPatternRegex

  override def tokenizeSubText(text: String, indexOffset: Int): Array[IndexedToken] = {
    splitPattern
      .findAllMatchIn(
        if (prefixForPieceId.isDefined || text.startsWith(" ")) text
        else " " + text)
      .map(tok => IndexedToken(tok.matched, tok.start + indexOffset, tok.end + indexOffset - 1))
      .toArray
  }

  def decodeTokens(tokens: Array[Int]): String = {
    val text = tokens
      .map(token => decoderVocab(token))
      .filter(x => !specialTokens.contains(x))
      .mkString("")

    val bytes =
      text.map(x => unicodeToByteMapping(x.toString)).map(x => x.toByte).toArray
    new String(bytes, Charset.forName("UTF-8"))
  }
}
