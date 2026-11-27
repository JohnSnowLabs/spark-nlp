/*
 * Copyright 2017-2026 John Snow Labs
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

package com.johnsnowlabs.ml.ai

import ai.onnxruntime.OnnxTensor
import com.johnsnowlabs.ml.onnx.{OnnxSession, OnnxWrapper}
import com.johnsnowlabs.ml.openvino.OpenvinoWrapper
import com.johnsnowlabs.ml.util.{ONNX, Openvino}
import com.johnsnowlabs.nlp.annotators.common._
import com.johnsnowlabs.nlp.annotators.tokenizer.bpe.{ModernBertTokenizer, SpecialTokens}
import com.johnsnowlabs.nlp.{ActivationFunction, Annotation}
import org.slf4j.{Logger, LoggerFactory}

import scala.collection.JavaConverters._
import scala.collection.mutable

/** @param onnxWrapper
  *   ModernBERT Model wrapper with ONNX Wrapper
  * @param openvinoWrapper
  *   ModernBERT Model wrapper with OpenVINO Wrapper
  * @param sentenceStartTokenId
  *   Id of sentence start Token
  * @param sentenceEndTokenId
  *   Id of sentence end Token.
  * @param sentencePadTokenId
  *   Id of the padding Token.
  * @param tags
  *   labels which model was trained with in order
  * @param merges
  *   Merges of the BPE tokenizer
  * @param vocabulary
  *   Vocabulary of the BPE tokenizer
  * @param addedTokens
  *   Added tokens of the BPE tokenizer
  */
private[johnsnowlabs] class ModernBertClassification(
    val onnxWrapper: Option[OnnxWrapper],
    val openvinoWrapper: Option[OpenvinoWrapper],
    val sentenceStartTokenId: Int,
    val sentenceEndTokenId: Int,
    val sentencePadTokenId: Int,
    tags: Map[String, Int],
    merges: Map[(String, String), Int],
    vocabulary: Map[String, Int],
    addedTokens: Map[String, Int],
    threshold: Float = 0.5f)
    extends Serializable
    with XXXForClassification {

  protected val logger: Logger = LoggerFactory.getLogger("ModernBertClassification")
  val detectedEngine: String =
    if (onnxWrapper.isDefined) ONNX.name
    else if (openvinoWrapper.isDefined) Openvino.name
    else ONNX.name
  private val onnxSessionOptions: Map[String, String] = new OnnxSession().getSessionOptions

  protected val sigmoidThreshold: Float = threshold

  @transient private lazy val bpeTokenizer: ModernBertTokenizer = {
    val specialTokens: SpecialTokens = SpecialTokens(
      vocabulary,
      startTokenString = "[CLS]",
      endTokenString = "[SEP]",
      unkTokenString = "[UNK]",
      maskTokenString = "[MASK]",
      padTokenString = "[PAD]",
      additionalStrings = addedTokens.keys.toArray)

    new ModernBertTokenizer(merges, vocabulary, specialTokens)
  }

  /** Encodes every token on its own, with a leading space, the same way the HuggingFace tokenizer
    * does for pre-tokenized input (`is_split_into_words=True`, `add_prefix_space=True`). This is
    * how ModernBERT token classifiers are trained and evaluated.
    */
  def tokenizeWithAlignment(
      sentences: Seq[TokenizedSentence],
      maxSeqLength: Int,
      caseSensitive: Boolean): Seq[WordpieceTokenizedSentence] = {

    sentences.map { tokenIndex =>
      // filter empty and only whitespace tokens
      val bertTokens =
        tokenIndex.indexedTokens.filter(x => x.token.nonEmpty && !x.token.equals(" ")).map {
          token =>
            val content = if (caseSensitive) token.token else token.token.toLowerCase()
            IndexedToken(content, token.begin, token.end)
        }
      // Leave room for [CLS] and [SEP]: only the pieces that are really sent to the model are
      // kept, so that every kept piece is aligned with its own logits. Tokens after the last
      // kept piece are not encoded at all.
      val maxPieces = maxSeqLength - 2
      val wordpieceTokens = mutable.ArrayBuffer[TokenPiece]()
      val tokens = bertTokens.iterator
      while (wordpieceTokens.length < maxPieces && tokens.hasNext)
        wordpieceTokens ++= bpeTokenizer.encodeWord(tokens.next())
      WordpieceTokenizedSentence(wordpieceTokens.take(maxPieces).toArray)
    }
  }

  def tokenizeSeqString(
      candidateLabels: Seq[String],
      maxSeqLength: Int,
      caseSensitive: Boolean): Seq[WordpieceTokenizedSentence] =
    throw new NotImplementedError("ModernBertClassification does not support zero-shot labels.")

  def tokenizeDocument(
      docs: Seq[Annotation],
      maxSeqLength: Int,
      caseSensitive: Boolean): Seq[WordpieceTokenizedSentence] =
    throw new NotImplementedError("ModernBertClassification does not support document input.")

  def tag(batch: Seq[Array[Int]]): Seq[Array[Array[Float]]] = {
    val batchLength = batch.length
    val maxSentenceLength = batch.map(encodedSentence => encodedSentence.length).max

    val rawScores = detectedEngine match {
      case ONNX.name => getRawScoresWithOnnx(batch)
      case Openvino.name => getRawScoresWithOv(batch)
      case _ => throw new NotImplementedError("TensorFlow is not supported.")
    }

    val dim = rawScores.length / (batchLength * maxSentenceLength)
    val batchScores: Array[Array[Array[Float]]] = rawScores
      .grouped(dim)
      .map(scores => calculateSoftmax(scores))
      .toArray
      .grouped(maxSentenceLength)
      .toArray

    batchScores
  }

  /** Builds the attention mask of a batch that was created by `encode`: 1 up to and including the
    * last `[SEP]` of a sequence, 0 for the padding after it.
    *
    * The mask is derived from the length of each sequence and not from the ids, as the id of the
    * padding token can also be the id of a real token: a word `[PAD]` in the text is encoded to
    * it and has to be attended to, like in the HuggingFace implementation.
    */
  private[johnsnowlabs] def attentionMask(batch: Seq[Array[Int]]): Array[Array[Long]] =
    batch.map { sentence =>
      val lastEndToken = sentence.lastIndexOf(sentenceEndTokenId)
      val unpaddedLength = if (lastEndToken < 0) sentence.length else lastEndToken + 1
      Array.tabulate(sentence.length)(index => if (index < unpaddedLength) 1L else 0L)
    }.toArray

  private def getRawScoresWithOnnx(batch: Seq[Array[Int]]): Array[Float] = {

    // [nb of encoded sentences , maxSentenceLength]
    val (runner, env) = onnxWrapper.get.getSession(onnxSessionOptions)

    val tokenTensors =
      OnnxTensor.createTensor(env, batch.map(x => x.map(x => x.toLong)).toArray)
    val maskTensors = OnnxTensor.createTensor(env, attentionMask(batch))

    val inputs =
      Map("input_ids" -> tokenTensors, "attention_mask" -> maskTensors).asJava

    try {
      val results = runner.run(inputs)
      try {
        val embeddings = results
          .get("logits")
          .get()
          .asInstanceOf[OnnxTensor]
          .getFloatBuffer
          .array()

        embeddings
      } finally if (results != null) results.close()
    } catch {
      case e: Exception =>
        // Log the exception as a warning
        logger.warn("Exception in getRawScoresWithOnnx", e)
        // Rethrow the exception to propagate it further
        throw e
    } finally {
      // Close tensors outside the try-catch to avoid repeated null checks.
      // These resources are initialized before the try-catch, so they should be closed here.
      tokenTensors.close()
      maskTensors.close()
    }
  }

  private def getRawScoresWithOv(batch: Seq[Array[Int]]): Array[Float] = {

    val maxSentenceLength = batch.map(_.length).max
    val batchLength = batch.length
    val shape = Array(batchLength, maxSentenceLength)
    val tokenTensors =
      new org.intel.openvino.Tensor(shape, batch.flatMap(x => x.map(xx => xx.toLong)).toArray)
    val maskTensors = new org.intel.openvino.Tensor(shape, attentionMask(batch).flatten)

    val inferRequest = openvinoWrapper.get.getCompiledModel().create_infer_request()
    inferRequest.set_tensor("input_ids", tokenTensors)
    inferRequest.set_tensor("attention_mask", maskTensors)

    inferRequest.infer()

    try {
      inferRequest
        .get_tensor("logits")
        .data()
    } catch {
      case e: Exception =>
        // Log the exception as a warning
        logger.warn("Exception in getRawScoresWithOv", e)
        // Rethrow the exception to propagate it further
        throw e
    }
  }

  def tagSequence(batch: Seq[Array[Int]], activation: String): Array[Array[Float]] = {
    val batchLength = batch.length

    val rawScores = detectedEngine match {
      case ONNX.name => getRawScoresWithOnnx(batch)
      case Openvino.name => getRawScoresWithOv(batch)
      case _ => throw new NotImplementedError("TensorFlow is not supported.")
    }

    val dim = rawScores.length / batchLength
    val batchScores: Array[Array[Float]] =
      rawScores
        .grouped(dim)
        .map(scores =>
          activation match {
            case ActivationFunction.softmax => calculateSoftmax(scores)
            case ActivationFunction.sigmoid => calculateSigmoid(scores)
            case _ => calculateSoftmax(scores)
          })
        .toArray

    batchScores
  }

  def tagZeroShotSequence(
      batch: Seq[Array[Int]],
      entailmentId: Int,
      contradictionId: Int,
      activation: String): Array[Array[Float]] =
    throw new NotImplementedError(
      "ModernBertClassification does not support zero-shot classification.")

  def tagSpan(batch: Seq[Array[Int]]): (Array[Array[Float]], Array[Array[Float]]) =
    throw new NotImplementedError("ModernBertClassification does not support span prediction.")

  /** All pieces of a word carry the indexes of that word, so only the piece that starts the word
    * is mapped back to its token. The label of a token is the one of its first piece.
    */
  def findIndexedToken(
      tokenizedSentences: Seq[TokenizedSentence],
      sentence: (WordpieceTokenizedSentence, Int),
      tokenPiece: TokenPiece): Option[IndexedToken] = {
    if (tokenPiece.isWordStart)
      tokenizedSentences(sentence._2).indexedTokens.find(p => p.begin == tokenPiece.begin)
    else None
  }

}
