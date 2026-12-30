package com.johnsnowlabs.nlp.annotators
import scala.collection.mutable

/** Splits texts recursively to match given length
  *
  * @param chunkSize
  *   Length of the text chunks, measured by `lengthFunction`
  * @param chunkOverlap
  *   Overlap of the text chunks
  * @param keepSeparators
  *   Whether to keep separators in the final chunks
  * @param patternsAreRegex
  *   Whether to interpret split patterns as regex
  * @param trimWhitespace
  *   Whether to trim the whitespace from the final chunks
  * @param lengthFunction
  *   Function to measure chunk length
  */
class TextSplitter(
    chunkSize: Int,
    chunkOverlap: Int,
    keepSeparators: Boolean,
    patternsAreRegex: Boolean,
    trimWhitespace: Boolean,
    lengthFunction: String => Int = _.length) {

  /** Joins splits to a chunk. Returns it with its begin index, adjusted for trimmed whitespace.
    */
  private def joinDocs(currentDoc: Seq[(String, Int)], separator: String): (String, Int) = {
    val joinSeparator = if (patternsAreRegex && !keepSeparators) "" else separator
    val joined = currentDoc.map(_._1).mkString(joinSeparator)
    val begin = currentDoc.head._2

    // Same definition of whitespace as String.trim
    if (trimWhitespace) (joined.trim, begin + joined.takeWhile(_ <= ' ').length)
    else (joined, begin)
  }

  /** Splits the given text with the separator.
    *
    * The separator is assumed to be regex (which was optionally escaped).
    *
    * @param text
    *   Text to split
    * @param separator
    *   Regex as String
    * @return
    *   Non-empty splits with their begin index in the text
    */
  private def splitTextWithRegex(text: String, separator: String): Seq[(String, Int)] = {
    val separatorSpans = if (separator.nonEmpty) {
      val pattern = if (keepSeparators) f"(?=$separator)" else separator
      pattern.r.findAllMatchIn(text).map(m => (m.start, m.end)).toVector
    } else Vector.empty

    val begins = 0 +: separatorSpans.map(_._2)
    val ends = separatorSpans.map(_._1) :+ text.length

    begins.zip(ends).collect {
      case (begin, end) if begin < end => (text.substring(begin, end), begin)
    }
  }

  /** Combines smaller text chunks into one that has about the size of chunk size.
    *
    * @param splits
    *   Splits from the previous separator with their begin index
    * @param separator
    *   The current separator
    * @return
    *   Merged chunks with their begin index
    */
  private def mergeSplits(splits: Seq[(String, Int)], separator: String): Seq[(String, Int)] = {
    val separatorLen = lengthFunction(separator)

    var docs: mutable.Seq[(String, Int)] = mutable.Seq()
    var currentDoc: mutable.Seq[(String, Int)] = mutable.Seq()
    var total: Int = 0

    splits.foreach { split =>
      val len = lengthFunction(split._1)

      def separatorLenNonEmpty = if (currentDoc.nonEmpty) separatorLen else 0

      def separatorLenActualText =
        if (currentDoc.length > 1) separatorLen
        else 0

      if (total + len + separatorLenNonEmpty > chunkSize) {
        if (currentDoc.nonEmpty) {
          val doc = joinDocs(currentDoc.toSeq, separator)
          if (doc._1.nonEmpty) {
            docs = docs :+ doc
          }

          def mergeLargerThanChunkSize =
            total + len + separatorLenNonEmpty > chunkSize && total > 0

          while (total > chunkOverlap || mergeLargerThanChunkSize) {
            total -= lengthFunction(currentDoc.head._1) + separatorLenActualText
            currentDoc = currentDoc.drop(1)
          }
        }
      }

      currentDoc = currentDoc :+ split
      total += len + separatorLenActualText
    }

    val doc = joinDocs(currentDoc.toSeq, separator)
    if (doc._1.nonEmpty) {
      docs = docs :+ doc
    }

    docs.toSeq
  }

  // noinspection RegExpRedundantEscape
  def escapeRegexIfNeeded(text: String) =
    if (patternsAreRegex) text
    else text.replaceAll("([\\\\\\.\\[\\{\\(\\*\\+\\?\\^\\$\\|])", "\\\\$1")

  /** Splits a text into chunks of roughly given chunk size. The separators are given in a list
    * and will be used in order.
    *
    * Inspired by LangChain's RecursiveCharacterTextSplitter.
    *
    * @param text
    *   Text to split
    * @param separators
    *   List of separators in decreasing priority
    * @return
    */
  def splitText(text: String, separators: Seq[String]): Seq[String] =
    splitRecursively(text, separators).map(_._1)

  /** Same as [[splitText]], but also returns the index in the text where each chunk was cut.
    *
    * The index is -1 if the chunk does not occur literally in the text, because separators within
    * it were removed.
    */
  def splitTextWithBegin(text: String, separators: Seq[String]): Seq[(String, Int)] =
    splitRecursively(text, separators).map { case (chunk, begin) =>
      (chunk, if (text.startsWith(chunk, begin)) begin else -1)
    }

  private def splitRecursively(text: String, separators: Seq[String]): Seq[(String, Int)] = {
    // Get appropriate separator to use
    val (separator: String, nextSeparators: Seq[String]) = separators
      .map(escapeRegexIfNeeded)
      .zipWithIndex
      .collectFirst {
        case (sep, _) if sep.isEmpty =>
          (sep, Seq.empty)
        case (sep, i) if sep.r.findFirstIn(text).isDefined =>
          (sep, separators.drop(i + 1))
      }
      .getOrElse(("", Seq.empty))

    val splits = splitTextWithRegex(text, separator)

    // Now go merging things, recursively splitting longer texts.
    var finalChunks: mutable.Seq[(String, Int)] = mutable.Seq()
    var goodSplits: mutable.Seq[(String, Int)] = mutable.Seq.empty
    val separatorStr = if (keepSeparators) "" else separator

    splits.foreach { case split @ (s, begin) =>
      if (lengthFunction(s) < chunkSize) {
        goodSplits = goodSplits :+ split
      } else {
        if (goodSplits.nonEmpty) {
          val mergedText = mergeSplits(goodSplits.toSeq, separatorStr)
          finalChunks = finalChunks ++ mergedText
          goodSplits = mutable.Seq.empty
        }
        if (nextSeparators.isEmpty) {
          finalChunks = finalChunks :+ split
        } else {
          val recursiveChunks = splitRecursively(s, nextSeparators).map {
            case (chunk, chunkBegin) => (chunk, begin + chunkBegin)
          }
          finalChunks = finalChunks ++ recursiveChunks
        }
      }
    }

    if (goodSplits.nonEmpty) {
      val mergedText = mergeSplits(goodSplits.toSeq, separatorStr)
      finalChunks = finalChunks ++ mergedText
    }

    finalChunks.toSeq
  }
}
