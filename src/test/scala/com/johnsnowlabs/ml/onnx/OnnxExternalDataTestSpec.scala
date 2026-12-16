/*
 * Copyright 2017-2024 John Snow Labs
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

package com.johnsnowlabs.ml.onnx

import ai.onnxruntime.OnnxTensor
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.tags.FastTest
import org.apache.commons.io.FileUtils
import org.scalatest.BeforeAndAfterEach
import org.scalatest.flatspec.AnyFlatSpec

import java.io.File
import java.nio.file.{Files, Path}
import java.nio.{ByteBuffer, ByteOrder}
import java.util.Collections

/** Loads a tiny real model whose weights live next to it in `encoder_model.onnx_data`, as exports
  * over 2GB do. The model multiplies its 3 inputs by its 3 weights (1, 2, 3).
  */
class OnnxExternalDataTestSpec
    extends AnyFlatSpec
    with WriteOnnxModel
    with ReadOnnxModel
    with BeforeAndAfterEach {

  override val onnxFile: String = "unused.onnx"

  private val models = new File("src/test/resources/onnx/models")
  private val graphName = "encoder_model.onnx"
  private val dataName = "encoder_model.onnx_data"
  private lazy val spark = ResourceHelper.spark
  private var tmp: Path = _

  override def beforeEach(): Unit = tmp = Files.createTempDirectory("onnx_external_data_spec")
  override def afterEach(): Unit = FileUtils.deleteDirectory(tmp.toFile)

  /** An export folder with the model in it, holding these weights. */
  private def exported(folder: String, weights: Float*): String = {
    val dir = Files.createDirectory(tmp.resolve(folder))
    Files.copy(new File(models, s"external_data/$graphName").toPath, dir.resolve(graphName))
    val bytes = ByteBuffer.allocate(4 * weights.length).order(ByteOrder.LITTLE_ENDIAN)
    weights.foreach(w => bytes.putFloat(w))
    Files.write(dir.resolve(dataName), bytes.array())
    dir.toString
  }

  /** The way `loadSavedModel` imports an export. */
  private def importModel(folder: String): OnnxWrapper =
    OnnxWrapper.read(
      spark,
      folder,
      zipped = false,
      useBundle = true,
      modelName = "encoder_model",
      onnxFileSuffix = None)

  private def weightsOf(wrapper: OnnxWrapper): Seq[Float] =
    OnnxExternalDataTestSpec.weightsOf(wrapper)

  private def runSparkJob(): Unit = assert(spark.sparkContext.parallelize(1 to 4).count() == 4)

  "importing an export with external weights" should "find them" taggedAs FastTest in {
    assert(weightsOf(importModel(exported("export", 1f, 2f, 3f))) == Seq(1f, 2f, 3f))
    runSparkJob()
  }

  it should "keep two models with the same file names apart" taggedAs FastTest in {
    val first = importModel(exported("first", 1f, 2f, 3f))
    val second = importModel(exported("second", 10f, 20f, 30f))
    // Same graph name again, but a different graph, with its weights inside.
    val third = Files.createDirectory(tmp.resolve("third"))
    Files.copy(new File(models, "dummy_model.onnx").toPath, third.resolve(graphName))
    val (session, _) = importModel(third.toString).getSession(new OnnxSession().getSessionOptions)

    assert(weightsOf(first) == Seq(1f, 2f, 3f))
    assert(weightsOf(second) == Seq(10f, 20f, 30f))
    assert(!session.getInputNames.contains("x"))
    runSparkJob()
  }

  it should "work in Spark tasks" taggedAs FastTest in {
    val wrapper = importModel(exported("export", 4f, 5f, 6f))
    val inTask = spark.sparkContext
      .parallelize(Seq(1), 1)
      .flatMap(_ => OnnxExternalDataTestSpec.weightsOf(wrapper))
      .collect()
    assert(inTask.toSeq == Seq(4f, 5f, 6f))
  }

  "external weight names" should "be found anywhere in a graph, but only inside its folder" taggedAs FastTest in {
    def entry(name: String): Array[Byte] = {
      val value = name.getBytes("UTF-8")
      val length =
        if (value.length < 128) Array(value.length.toByte)
        else Array((value.length & 0x7f | 0x80).toByte, (value.length >> 7).toByte)
      "\n\blocation\u0012".getBytes("UTF-8") ++ length ++ value
    }
    val long = "w" * 200
    // The second one straddles the 1MB windows the graph is read in.
    val graph = entry("first.bin") ++ Array.fill[Byte]((1 << 20) - 30)(10) ++ entry(long) ++
      entry("../outside") ++ entry("/etc/hosts") ++ entry("first.bin") ++ entry("last.onnx.data")
    val file = Files.write(tmp.resolve("graph.onnx"), graph).toFile
    assert(OnnxWrapper.externalDataNames(file) == Seq("first.bin", long, "last.onnx.data"))
  }

  "a saved model with external weights" should "survive load, save and load again" taggedAs FastTest in {
    // Annotators pick their own names for the saved graph, unrelated to the name of the weights.
    Seq("decoder_model.onnx", "some_annotator_onnx").foreach { savedName =>
      def save(wrapper: OnnxWrapper, folder: String): String = {
        val dir = Files.createDirectory(tmp.resolve(s"${savedName}_$folder")).toString
        writeOnnxModels(dir, spark, Seq((wrapper, savedName)), "_spec")
        dir
      }
      def load(folder: String): OnnxWrapper =
        readOnnxModels(folder, spark, Seq(savedName), "_spec")(savedName)

      val imported = importModel(exported(s"export_$savedName", 7f, 8f, 9f))
      val loaded = load(save(imported, "saved"))
      runSparkJob()
      val reloaded = load(save(loaded, "saved_again"))
      runSparkJob()
      assert(weightsOf(loaded) == Seq(7f, 8f, 9f))
      assert(weightsOf(reloaded) == Seq(7f, 8f, 9f))
      val single = readOnnxModel(
        tmp.resolve(s"${savedName}_saved").toString,
        spark,
        "_spec",
        modelName = Some(savedName))
      assert(weightsOf(single) == Seq(7f, 8f, 9f))
    }
  }
}

object OnnxExternalDataTestSpec {

  def weightsOf(wrapper: OnnxWrapper): Seq[Float] = {
    val (session, env) = wrapper.getSession(new OnnxSession().getSessionOptions)
    val ones = OnnxTensor.createTensor(env, Array(1f, 1f, 1f))
    val result = session.run(Collections.singletonMap("x", ones))
    try result.get(0).getValue.asInstanceOf[Array[Float]].toSeq
    finally {
      result.close()
      ones.close()
    }
  }
}
