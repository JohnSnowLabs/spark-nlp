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

import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.tags.FastTest
import com.johnsnowlabs.util.FileHelper
import org.scalatest.BeforeAndAfter
import org.scalatest.flatspec.AnyFlatSpec

import java.io.{File, FileOutputStream}
import java.nio.file.{Files, Paths}
import java.util.UUID

/** Regression coverage for the `dataFilePostfix` mismatch that broke reloading
  * `SpeakerDiarizer`'s bundled ASR sub-model: `readOnnxModels` defaults to a `"_data"` postfix,
  * but `WhisperForCTC` (and now `SpeakerDiarizer`) write/read their external ONNX data files with
  * a `".onnx_data"` postfix, so the reader must be told to look for that exact suffix or it
  * silently fails to find (and thus never copies) the real external-data file.
  *
  * We can't require a multi-gigabyte real model just to exercise this path, but the mechanism
  * being tested - discovering and copying a same-directory companion file by name - doesn't
  * depend on the main model's size, only on the two filenames matching the documented
  * `${suffix}_${modelNameWithoutSuffix}${dataFilePostfix}` convention. A real (if tiny) ONNX
  * model plus a manufactured companion file with that exact name is a faithful, cheap stand-in.
  */
class OnnxDataFilePostfixSpec
    extends AnyFlatSpec
    with WriteOnnxModel
    with ReadOnnxModel
    with BeforeAndAfter {

  override val onnxFile: String = "unused.onnx"

  private val dummyModelPath: String = "src/test/resources/onnx/models/dummy_model.onnx"
  // Not "_speaker_diarizer": files added to the SparkContext are shared by name across the whole
  // test run, so a fake one must not collide with a real diarizer's data file.
  private val suffix = "_data_postfix_spec"
  private val modelName = "asr_encoder_model"

  private var destDir: String = _

  before {
    destDir = Files
      .createTempDirectory(UUID.randomUUID().toString.takeRight(12) + "_onnx_data_postfix")
      .toAbsolutePath
      .toString

    // A real, valid zipped ONNX model at destDir/asr_encoder_model - the same dummy model and
    // saveToFile path already exercised by OnnxWrapperTestSpec.
    ResourceHelper.spark.sparkContext.addFile(dummyModelPath)
    val onnxFileName = Some(new File(dummyModelPath).getName)
    new OnnxWrapper(onnxFileName, None).saveToFile(Paths.get(destDir, modelName).toString)

    // A manufactured "external data" companion file, named exactly the way readOnnxModel expects
    // to find one: ${suffix}_${modelNameWithoutSuffix}${dataFilePostfix}.
    val companion = new File(destDir, s"${suffix}_$modelName.onnx_data")
    val out = new FileOutputStream(companion)
    try out.write("dummy external tensor data".getBytes)
    finally out.close()
  }

  after {
    FileHelper.delete(destDir)
  }

  /** `readOnnxModels` deletes its temp folder on return. Spark re-reads an added file from where
    * it was added before running a task, so here that would fail every later job in the shared
    * test session. Read through `readOnnxModel` into a folder that lives as long as the JVM.
    */
  private def read(postfix: String): OnnxWrapper = {
    val tmpFolder = Files.createTempDirectory("onnx_data_postfix_read").toFile
    org.apache.commons.io.FileUtils.forceDeleteOnExit(tmpFolder)
    readOnnxModel(
      destDir,
      ResourceHelper.spark,
      suffix,
      modelName = Some(modelName),
      tmpFolder = Some(tmpFolder.getAbsolutePath),
      dataFilePostfix = Some(postfix))
  }

  "readOnnxModel" should "find and attach the .onnx_data companion file when given the matching postfix" taggedAs FastTest in {
    assert(
      read(".onnx_data").dataFileDirectory.isDefined,
      "expected the external .onnx_data file to be located and attached to the wrapper")
  }

  it should "silently miss the same file under the default \"_data\" postfix" taggedAs FastTest in {
    assert(
      read("_data").dataFileDirectory.isEmpty,
      "this documents the exact bug that was fixed: the default postfix doesn't match how " +
        "WhisperForCTC/SpeakerDiarizer actually name their external data files, so the real " +
        "file is silently never found or copied")
  }

  it should "leave the shared Spark session able to run tasks" taggedAs FastTest in {
    read(".onnx_data")
    assert(ResourceHelper.spark.sparkContext.parallelize(1 to 4, 4).count() == 4)
  }
}
