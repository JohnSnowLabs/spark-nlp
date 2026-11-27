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

package com.johnsnowlabs.nlp.annotators.classifier.dl

import com.johnsnowlabs.ml.ai.ModernBertClassification
import com.johnsnowlabs.ml.onnx.{OnnxWrapper, ReadOnnxModel, WriteOnnxModel}
import com.johnsnowlabs.ml.openvino.{OpenvinoWrapper, ReadOpenvinoModel, WriteOpenvinoModel}
import com.johnsnowlabs.ml.util.LoadExternalModel.{
  loadJsonStringAsset,
  loadTextAsset,
  modelSanityCheck,
  notSupportedEngineError
}
import com.johnsnowlabs.ml.util.{ONNX, Openvino, TensorFlow}
import com.johnsnowlabs.nlp._
import com.johnsnowlabs.nlp.annotators.common._
import com.johnsnowlabs.nlp.serialization.MapFeature
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.ml.param.{IntParam, ParamValidators}
import org.apache.spark.ml.util.Identifiable
import org.apache.spark.sql.SparkSession
import org.json4s._
import org.json4s.jackson.JsonMethods._

/** ModernBertForTokenClassification can load ModernBERT Models with a token classification head
  * on top (a linear layer on top of the hidden-states output) e.g. for Named-Entity-Recognition
  * (NER) tasks.
  *
  * Models are imported with `loadSavedModel` of the companion object from a HuggingFace
  * `ModernBertForTokenClassification` that was exported to ONNX. The folder has to contain the
  * exported `model.onnx` and an `assets` folder with the `tokenizer.json` of the model and a
  * `labels.txt` (one label per line, in the order of the ids of the model):
  * {{{
  * val tokenClassifier = ModernBertForTokenClassification.loadSavedModel("/path/to/export", spark)
  *   .setInputCols("token", "document")
  *   .setOutputCol("label")
  * }}}
  *
  * Every token is encoded on its own with a leading space, the way the HuggingFace tokenizer
  * encodes pre-tokenized input (`is_split_into_words=True`, `add_prefix_space=True`). The label
  * of a token is the label predicted for its first sub-token.
  *
  * The annotator tags the tokens of its `token` column, usually the ones of the Spark NLP
  * `Tokenizer`, and sends every sentence of its `document` column to the model on its own. Its
  * tags can therefore differ from those of a HuggingFace pipeline for the same text, which splits
  * the words in another way or sees the whole document at once.
  *
  * '''Note:''' The annotator does not split long inputs into several windows. The sub-tokens of a
  * sentence (or of the document, if no sentence detector is used) that exceed `maxSentenceLength`
  * are truncated and their tokens do not get a label, like in the other token classification
  * annotators. For long documents use a sentence detector or another way of splitting the text
  * upstream.
  *
  * For available pretrained models please see the
  * [[https://sparknlp.org/models?task=Named+Entity+Recognition Models Hub]].
  *
  * and the
  * [[https://github.com/JohnSnowLabs/spark-nlp/blob/master/src/test/scala/com/johnsnowlabs/nlp/annotators/classifier/dl/ModernBertForTokenClassificationTestSpec.scala ModernBertForTokenClassificationTestSpec]].
  * To see which models are compatible and how to import them see
  * [[https://github.com/JohnSnowLabs/spark-nlp/discussions/5669]].
  *
  * '''Sources''' :
  *
  * [[https://arxiv.org/abs/2412.13663 Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference]]
  *
  * [[https://huggingface.co/answerdotai/ModernBERT-base]]
  *
  * ==Example==
  * {{{
  * import spark.implicits._
  * import com.johnsnowlabs.nlp.base._
  * import com.johnsnowlabs.nlp.annotator._
  * import org.apache.spark.ml.Pipeline
  *
  * val documentAssembler = new DocumentAssembler()
  *   .setInputCol("text")
  *   .setOutputCol("document")
  *
  * val tokenizer = new Tokenizer()
  *   .setInputCols("document")
  *   .setOutputCol("token")
  *
  * val tokenClassifier = ModernBertForTokenClassification.loadSavedModel("/path/to/export", spark)
  *   .setInputCols("token", "document")
  *   .setOutputCol("label")
  *   .setCaseSensitive(true)
  *
  * val pipeline = new Pipeline().setStages(Array(
  *   documentAssembler,
  *   tokenizer,
  *   tokenClassifier
  * ))
  *
  * val data = Seq("John Lenon was born in London and lived in Paris. My name is Sarah and I live in London").toDF("text")
  * val result = pipeline.fit(data).transform(data)
  *
  * result.select("label.result").show(false)
  * +------------------------------------------------------------------------------------+
  * |result                                                                              |
  * +------------------------------------------------------------------------------------+
  * |[B-PER, I-PER, O, O, O, B-LOC, O, O, O, B-LOC, O, O, O, O, B-PER, O, O, O, O, B-LOC]|
  * +------------------------------------------------------------------------------------+
  * }}}
  *
  * @see
  *   [[ModernBertForTokenClassification]] for token-level classification
  * @see
  *   [[com.johnsnowlabs.nlp.embeddings.ModernBertEmbeddings ModernBertEmbeddings]] for the
  *   embeddings of the same architecture
  * @see
  *   [[https://sparknlp.org/docs/en/annotators Annotators Main Page]] for a list of transformer
  *   based classifiers
  * @param uid
  *   required uid for storing annotator to disk
  * @groupname anno Annotator types
  * @groupdesc anno
  *   Required input and expected output annotator types
  * @groupname Ungrouped Members
  * @groupname param Parameters
  * @groupname setParam Parameter setters
  * @groupname getParam Parameter getters
  * @groupname Ungrouped Members
  * @groupprio param  1
  * @groupprio anno  2
  * @groupprio Ungrouped 3
  * @groupprio setParam  4
  * @groupprio getParam  5
  * @groupdesc param
  *   A list of (hyper-)parameter keys this annotator can take. Users can set and get the
  *   parameter values through setters and getters, respectively.
  */
class ModernBertForTokenClassification(override val uid: String)
    extends AnnotatorModel[ModernBertForTokenClassification]
    with HasBatchedAnnotate[ModernBertForTokenClassification]
    with WriteOnnxModel
    with WriteOpenvinoModel
    with HasCaseSensitiveProperties
    with HasEngine {

  /** Annotator reference id. Used to identify elements in metadata or to refer to this annotator
    * type
    */
  def this() = this(Identifiable.randomUID("ModernBertForTokenClassification"))

  /** Input Annotator Types: DOCUMENT, TOKEN
    *
    * @group anno
    */
  override val inputAnnotatorTypes: Array[String] =
    Array(AnnotatorType.DOCUMENT, AnnotatorType.TOKEN)

  /** Output Annotator Types: NAMED_ENTITY
    *
    * @group anno
    */
  override val outputAnnotatorType: AnnotatorType = AnnotatorType.NAMED_ENTITY

  def sentenceStartTokenId: Int = {
    $$(vocabulary)("[CLS]")
  }

  def sentenceEndTokenId: Int = {
    $$(vocabulary)("[SEP]")
  }

  def padTokenId: Int = {
    $$(vocabulary)("[PAD]")
  }

  /** Vocabulary used to encode the words to ids with the BPE tokenizer
    *
    * @group param
    */
  val vocabulary: MapFeature[String, Int] = new MapFeature(this, "vocabulary").setProtected()

  /** @group setParam */
  def setVocabulary(value: Map[String, Int]): this.type = set(vocabulary, value)

  /** Labels used to decode predicted IDs back to string tags
    *
    * @group param
    */
  val labels: MapFeature[String, Int] = new MapFeature(this, "labels").setProtected()

  /** @group setParam */
  def setLabels(value: Map[String, Int]): this.type = set(labels, value)

  /** Returns labels used to train this model */
  def getClasses: Array[String] = {
    $$(labels).keys.toArray
  }

  /** Merges used by the BPE tokenizer
    *
    * @group param
    */
  val merges: MapFeature[(String, String), Int] = new MapFeature(this, "merges").setProtected()

  /** @group setParam */
  def setMerges(value: Map[(String, String), Int]): this.type = set(merges, value)

  /** Added tokens for the BPE tokenizer
    *
    * @group param
    */
  val addedTokens: MapFeature[String, Int] = new MapFeature(this, "addedTokens").setProtected()

  /** @group setParam */
  def setAddedTokens(value: Map[String, Int]): this.type = set(addedTokens, value)

  /** Max sentence length to process (Default: `512`). ModernBERT supports up to `8192`. The
    * default is `512` and not the architecture limit, because that is the length HuggingFace
    * ModernBERT token classifiers are commonly fine-tuned and evaluated with, and because memory
    * and runtime grow with the sequence length.
    *
    * @group param
    */
  val maxSentenceLength =
    new IntParam(
      this,
      "maxSentenceLength",
      "Max sentence length to process, including [CLS] and [SEP] (3 to 8192)",
      // also checks values that do not come through the setter, e.g. from the Python API
      ParamValidators.inRange(3, 8192))

  /** @group setParam */
  def setMaxSentenceLength(value: Int): this.type = {
    require(
      value <= 8192,
      "ModernBERT models do not support sequences longer than 8192 because of trainable positional embeddings.")
    require(
      value >= 3,
      "The maxSentenceLength must be at least 3: [CLS] and [SEP] are part of the sequence, " +
        "so smaller values leave no room for a word piece.")
    set(maxSentenceLength, value)
    this
  }

  /** @group getParam */
  def getMaxSentenceLength: Int = $(maxSentenceLength)

  private var _model: Option[Broadcast[ModernBertClassification]] = None

  /** @group setParam */
  def setModelIfNotSet(
      spark: SparkSession,
      onnxWrapper: Option[OnnxWrapper],
      openvinoWrapper: Option[OpenvinoWrapper]): ModernBertForTokenClassification = {
    if (_model.isEmpty) {
      _model = Some(
        spark.sparkContext.broadcast(
          new ModernBertClassification(
            onnxWrapper,
            openvinoWrapper,
            sentenceStartTokenId,
            sentenceEndTokenId,
            padTokenId,
            tags = $$(labels),
            $$(merges),
            $$(vocabulary),
            $$(addedTokens))))
    }

    this
  }

  /** @group getParam */
  def getModelIfNotSet: ModernBertClassification = _model.get.value

  /** Whether to lowercase tokens or not
    *
    * @group setParam
    */
  override def setCaseSensitive(value: Boolean): this.type = {
    set(this.caseSensitive, value)
  }

  setDefault(batchSize -> 8, maxSentenceLength -> 512, caseSensitive -> true)

  /** takes a document and annotations and produces new annotations of this annotator's annotation
    * type
    *
    * @param batchedAnnotations
    *   Annotations that correspond to inputAnnotationCols generated by previous annotators if any
    * @return
    *   any number of annotations processed for every input annotation. Not necessary one to one
    *   relationship
    */
  override def batchAnnotate(batchedAnnotations: Seq[Array[Annotation]]): Seq[Seq[Annotation]] = {
    val rowsOfTokenizedSentences: Seq[Seq[TokenizedSentence]] =
      batchedAnnotations.map(annotations => TokenizedWithSentence.unpack(annotations))

    getModelIfNotSet.predictGrouped(
      rowsOfTokenizedSentences,
      $(batchSize),
      $(maxSentenceLength),
      $(caseSensitive),
      $$(labels))
  }

  override def onWrite(path: String, spark: SparkSession): Unit = {
    super.onWrite(path, spark)
    val suffix = "_modernbert_classification"

    getEngine match {
      case ONNX.name =>
        writeOnnxModel(
          path,
          spark,
          getModelIfNotSet.onnxWrapper.get,
          suffix,
          ModernBertForTokenClassification.onnxFile)
      case Openvino.name =>
        writeOpenvinoModel(
          path,
          spark,
          getModelIfNotSet.openvinoWrapper.get,
          "openvino_model.xml",
          ModernBertForTokenClassification.openvinoFile)
      case _ =>
        throw new Exception(notSupportedEngineError)
    }

  }

}

trait ReadablePretrainedModernBertForTokenModel
    extends ParamsAndFeaturesReadable[ModernBertForTokenClassification]
    with HasPretrained[ModernBertForTokenClassification] {
  override val defaultModelName: Some[String] = Some("modernbert_base_token_classifier")

  /** Java compliant-overrides */
  override def pretrained(): ModernBertForTokenClassification = super.pretrained()

  override def pretrained(name: String): ModernBertForTokenClassification = super.pretrained(name)

  override def pretrained(name: String, lang: String): ModernBertForTokenClassification =
    super.pretrained(name, lang)

  override def pretrained(
      name: String,
      lang: String,
      remoteLoc: String): ModernBertForTokenClassification =
    super.pretrained(name, lang, remoteLoc)
}

trait ReadModernBertForTokenDLModel extends ReadOnnxModel with ReadOpenvinoModel {
  this: ParamsAndFeaturesReadable[ModernBertForTokenClassification] =>

  override val onnxFile: String = "modernbert_classification_onnx"
  override val openvinoFile: String = "modernbert_classification_openvino"

  def readModel(
      instance: ModernBertForTokenClassification,
      path: String,
      spark: SparkSession): Unit = {

    instance.getEngine match {
      case ONNX.name =>
        val onnxWrapper =
          readOnnxModel(
            path,
            spark,
            "_modernbert_classification_onnx",
            zipped = true,
            useBundle = false,
            None)
        instance.setModelIfNotSet(spark, Some(onnxWrapper), None)

      case Openvino.name =>
        val openvinoWrapper =
          readOpenvinoModel(path, spark, "_modernbert_classification_openvino")
        instance.setModelIfNotSet(spark, None, Some(openvinoWrapper))

      case _ =>
        throw new Exception(notSupportedEngineError)
    }

  }

  addReader(readModel)

  def loadSavedModel(
      modelPath: String,
      spark: SparkSession,
      useOpenvino: Boolean = false): ModernBertForTokenClassification = {

    val (localModelPath, detectedEngine) = modelSanityCheck(modelPath)

    implicit val formats: DefaultFormats.type = DefaultFormats // for json4s

    val tokenizerConfig: JValue = parse(loadJsonStringAsset(localModelPath, "tokenizer.json"))

    // extract vocab from tokenizer.json ( model -> vocab)
    var vocabs: Map[String, Int] =
      (tokenizerConfig \ "model" \ "vocab").extract[Map[String, Int]]

    // extract merges from tokenizer.json ( model -> merges)
    // Merges can be either strings like "Ġ Ġ" or arrays like ["Ġ", "Ġ"]
    val bytePairs = (tokenizerConfig \ "model" \ "merges") match {
      case JArray(items) =>
        items.zipWithIndex.flatMap { case (item, idx) =>
          item match {
            case JString(s) =>
              val parts = s.split(" ")
              if (parts.length == 2) Some(((parts(0), parts(1)), idx)) else None
            case JArray(List(JString(c1), JString(c2))) =>
              Some(((c1, c2), idx))
            case _ => None
          }
        }.toMap
      case _ => Map.empty[(String, String), Int]
    }

    // extract added_tokens from tokenizer.json (added_tokens)
    val addedTokens: Map[String, Int] = (tokenizerConfig \ "added_tokens")
      .extract[List[Map[String, Any]]]
      .map { token =>
        val id = token("id").asInstanceOf[BigInt].toInt
        val content = token("content").asInstanceOf[String]
        (content, id)
      }
      .toMap
    // Add the added tokens to the vocabulary
    addedTokens.foreach { case (content, id) =>
      vocabs = vocabs.updated(content, id)
    }

    val labels = loadTextAsset(localModelPath, "labels.txt").zipWithIndex.toMap

    /*Universal parameters for all engines*/
    val annotatorModel = new ModernBertForTokenClassification()
      .setVocabulary(vocabs)
      .setMerges(bytePairs)
      .setAddedTokens(addedTokens)
      .setLabels(labels)

    val modelEngine =
      if (useOpenvino)
        Openvino.name
      else
        detectedEngine
    annotatorModel.set(annotatorModel.engine, modelEngine)

    modelEngine match {
      case TensorFlow.name =>
        throw new NotImplementedError("Tensorflow models are not supported.")
      case ONNX.name =>
        val onnxWrapper =
          OnnxWrapper.read(spark, localModelPath, zipped = false, useBundle = true)
        annotatorModel
          .setModelIfNotSet(spark, Some(onnxWrapper), None)

      case Openvino.name =>
        val ovWrapper: OpenvinoWrapper =
          OpenvinoWrapper.read(
            spark,
            localModelPath,
            zipped = false,
            useBundle = true,
            detectedEngine = detectedEngine)
        annotatorModel
          .setModelIfNotSet(spark, None, Some(ovWrapper))

      case _ =>
        throw new Exception(notSupportedEngineError)
    }

    annotatorModel
  }
}

/** This is the companion object of [[ModernBertForTokenClassification]]. Please refer to that
  * class for the documentation.
  */
object ModernBertForTokenClassification
    extends ReadablePretrainedModernBertForTokenModel
    with ReadModernBertForTokenDLModel
