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

package com.johnsnowlabs.tags

import org.scalatest.Tag

object FastTest extends Tag("com.johnsnowlabs.tags.FastTest")
object SlowTest extends Tag("com.johnsnowlabs.tags.SlowTest")

// Opt-in pilot dimensions; existing tests need not carry these tags.
// Engine tags name every engine a case needs, helper models included.
object LlamaCpp extends Tag("com.johnsnowlabs.tags.LlamaCpp")
object ONNX extends Tag("com.johnsnowlabs.tags.ONNX")
object TensorFlow extends Tag("com.johnsnowlabs.tags.TensorFlow")
object OpenVINO extends Tag("com.johnsnowlabs.tags.OpenVINO")
object Embeddings extends Tag("com.johnsnowlabs.tags.Embeddings")
object Classification extends Tag("com.johnsnowlabs.tags.Classification")
object Extraction extends Tag("com.johnsnowlabs.tags.Extraction")
object Generation extends Tag("com.johnsnowlabs.tags.Generation")
object Ranking extends Tag("com.johnsnowlabs.tags.Ranking")
object SpeechRecognition extends Tag("com.johnsnowlabs.tags.SpeechRecognition")
object Ingestion extends Tag("com.johnsnowlabs.tags.Ingestion")
object PipelineInfrastructure extends Tag("com.johnsnowlabs.tags.PipelineInfrastructure")
object TextProcessing extends Tag("com.johnsnowlabs.tags.TextProcessing")
object Text extends Tag("com.johnsnowlabs.tags.Text")
object Vision extends Tag("com.johnsnowlabs.tags.Vision")
object Audio extends Tag("com.johnsnowlabs.tags.Audio")
object Mixed extends Tag("com.johnsnowlabs.tags.Mixed")
// Doesn't fit a 2-CPU, 12.7 GB runner with the 4 GB Scala test heap even when it runs alone in a fresh JVM: it runs out
// of memory or takes more than 30 minutes. Cases that only run out of memory together in one suite don't count. The
// same test in the other language gets the tag too.
object ResourceIntensiveTest extends Tag("com.johnsnowlabs.tags.ResourceIntensiveTest")
// Needs an account with an outside service (Pinecone, for example) and may write to it.
object ExternalServiceTest extends Tag("com.johnsnowlabs.tags.ExternalServiceTest")

object TestTaxonomy {
  val tags: Map[String, Tag] = Seq(
    FastTest,
    SlowTest,
    LlamaCpp,
    ONNX,
    TensorFlow,
    OpenVINO,
    Embeddings,
    Classification,
    Extraction,
    Generation,
    Ranking,
    SpeechRecognition,
    Ingestion,
    PipelineInfrastructure,
    TextProcessing,
    Text,
    Vision,
    Audio,
    Mixed,
    ResourceIntensiveTest,
    ExternalServiceTest).map(tag => tag.name.split('.').last -> tag).toMap

  /** Accept Scala tag names and the Python marker vocabulary used by teammates. */
  val names: Map[String, Tag] = tags ++ Map(
    "fast" -> FastTest,
    "slow" -> SlowTest,
    "llama_cpp" -> LlamaCpp,
    "onnx" -> ONNX,
    "tensorflow" -> TensorFlow,
    "openvino" -> OpenVINO,
    "embeddings" -> Embeddings,
    "classification" -> Classification,
    "extraction" -> Extraction,
    "generation" -> Generation,
    "ranking" -> Ranking,
    "speech_recognition" -> SpeechRecognition,
    "ingestion" -> Ingestion,
    "pipeline_infrastructure" -> PipelineInfrastructure,
    "text_processing" -> TextProcessing,
    "text" -> Text,
    "vision" -> Vision,
    "audio" -> Audio,
    "mixed" -> Mixed,
    "resource_intensive" -> ResourceIntensiveTest,
    "external_service" -> ExternalServiceTest)
}
