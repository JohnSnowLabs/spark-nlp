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

package com.johnsnowlabs.ml.tensorflow.sentencepiece

import org.apache.commons.io.FileUtils
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.spark.sql.SparkSession

import java.io.File
import java.nio.file.{Files, Paths}
import java.util.UUID

private[johnsnowlabs] class SentencePieceWrapper(var sppModel: Array[Byte]) extends Serializable {

  @transient @volatile private var mspp: SentencePieceProcessor = _

  def getSppModel: SentencePieceProcessor = {
    var processor = mspp
    if (processor == null) this.synchronized {
      processor = mspp
      if (processor == null) {
        val loaded = new SentencePieceProcessor()
        try loaded.loadFromSerializedProto(sppModel)
        catch {
          case failure: Throwable =>
            try loaded.close()
            catch {
              case closeFailure: Throwable =>
                if (closeFailure ne failure) failure.addSuppressed(closeFailure)
            }
            throw failure
        }
        mspp = loaded
        processor = loaded
      }
    }
    processor
  }

}

object SentencePieceWrapper {

  def read(path: String): SentencePieceWrapper = {
    val byteArray = Files.readAllBytes(Paths.get(path))
    val sppWrapper = new SentencePieceWrapper(byteArray)
    val spp = new SentencePieceProcessor()
    try spp.loadFromSerializedProto(byteArray)
    catch {
      case failure: Throwable =>
        try spp.close()
        catch {
          case closeFailure: Throwable =>
            if (closeFailure ne failure) failure.addSuppressed(closeFailure)
        }
        throw failure
    }

    sppWrapper.mspp = spp
    sppWrapper
  }
}

trait WriteSentencePieceModel {
  def writeSentencePieceModel(
      path: String,
      spark: SparkSession,
      spp: SentencePieceWrapper,
      suffix: String,
      filename: String): Unit = {

    val uri = com.johnsnowlabs.nlp.util.io.ResourceHelper.hadoopUriFromPath(path)
    val fs = FileSystem.get(uri, spark.sparkContext.hadoopConfiguration)

    // 1. Create tmp folder
    val tmpFolder = Files
      .createTempDirectory(UUID.randomUUID().toString.takeRight(12) + suffix)
      .toAbsolutePath
      .toString

    val sppFile = Paths.get(tmpFolder, filename).toString

    // 2. Save Tensorflow state
    FileUtils.writeByteArrayToFile(new File(sppFile), spp.sppModel)
    // 3. Copy to dest folder
    fs.copyFromLocalFile(new Path(sppFile), new Path(path))

    // 4. Remove tmp folder
    FileUtils.deleteDirectory(new File(tmpFolder))
  }
}

trait ReadSentencePieceModel {
  val sppFile: String

  def readSentencePieceModel(
      path: String,
      spark: SparkSession,
      suffix: String,
      filename: String): SentencePieceWrapper = {

    val uri = com.johnsnowlabs.nlp.util.io.ResourceHelper.hadoopUriFromPath(path)
    val fs = FileSystem.get(uri, spark.sparkContext.hadoopConfiguration)

    val tmpFolder = Files
      .createTempDirectory(UUID.randomUUID().toString.takeRight(12) + suffix)
      .toAbsolutePath

    try {
      val source = new Path(path, filename)
      fs.copyToLocalFile(source, new Path(tmpFolder.toString))
      val localFile = tmpFolder.resolve(filename)
      val byteArray = Files.readAllBytes(localFile)
      new SentencePieceWrapper(byteArray)
    } finally {
      try {
        FileUtils.deleteDirectory(tmpFolder.toFile)
      } catch {
        case _: Exception => // Ignore cleanup failures.
      }
    }
  }
}
