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

package com.johnsnowlabs.ml.onnx

import ai.onnxruntime.OrtSession.SessionOptions
import ai.onnxruntime.OrtSession.SessionOptions.{ExecutionMode, OptLevel}
import ai.onnxruntime.providers.OrtCUDAProviderOptions
import ai.onnxruntime.{OrtEnvironment, OrtSession}
import com.johnsnowlabs.ml.util.LoadExternalModel
import com.johnsnowlabs.util.{ConfigHelper, FileHelper, ZipArchiveUtil}
import org.apache.spark.{SparkEnv, SparkFiles}
import org.apache.spark.sql.SparkSession
import org.slf4j.{Logger, LoggerFactory}

import java.io._
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths}
import java.util.UUID
import scala.collection.mutable
import scala.util.{Failure, Success, Try}

class OnnxWrapper(var modelFileName: Option[String] = None, var dataFileDirectory: Option[String])
    extends Serializable {

  /** For Deserialization */
  def this() = {
    this(null, null)
  }

  // Important for serialization on none-kyro serializers
  @transient private var ortSession: OrtSession = _
  @transient private var ortEnv: OrtEnvironment = _

  /** The weight files the graph refers to: the name it knows them by -> their name in SparkFiles.
    */
  private[onnx] var externalDataFiles: Map[String, String] = Map.empty

  def getSession(onnxSessionOptions: Map[String, String]): (OrtSession, OrtEnvironment) =
    this.synchronized {
      if (ortSession == null && ortEnv == null) {
        val modelFilePath = if (modelFileName.isDefined) {
          if (externalDataFiles.isEmpty) SparkFiles.get(modelFileName.get)
          else linkWithExternalData()
        } else {
          throw new UnsupportedOperationException("modelFileName not defined")
        }

        val (session, env) =
          OnnxWrapper.withSafeOnnxModelLoader(onnxSessionOptions, Some(modelFilePath))
        ortEnv = env
        ortSession = session
      }
      (ortSession, ortEnv)
    }

  /** ONNX Runtime looks for weight files next to the graph, under the names the graph knows them
    * by. SparkFiles is one flat folder where those names could clash between models, so each
    * session gets its own folder in there, which Spark deletes with the rest.
    */
  private def linkWithExternalData(): String = {
    val folder = Files.createTempDirectory(Paths.get(SparkFiles.getRootDirectory()), "onnx")
    externalDataFiles.foreach { case (name, registeredName) =>
      OnnxWrapper.linkOrCopy(Paths.get(SparkFiles.get(registeredName)), folder.resolve(name))
    }
    OnnxWrapper
      .linkOrCopy(Paths.get(SparkFiles.get(modelFileName.get)), folder.resolve(modelFileName.get))
      .toString
  }

  def saveToFile(file: String, zip: Boolean = true): Unit = {
    // 1. Create tmp director
    val tmpFolder = Files
      .createTempDirectory(UUID.randomUUID().toString.takeRight(12) + "_onnx")
      .toAbsolutePath
      .toString

    val tmpModelFilePath = SparkFiles.get(modelFileName.get)
    // 2. Zip folder
    if (zip) ZipArchiveUtil.zip(tmpModelFilePath, file)

    // 3. Remove tmp directory
    FileHelper.delete(tmpFolder)
  }

}

/** Companion object */
object OnnxWrapper {
  private[OnnxWrapper] val logger: Logger = LoggerFactory.getLogger("OnnxWrapper")

  // TODO: make sure this.synchronized is needed or it's not a bottleneck
  private[onnx] def withSafeOnnxModelLoader(
      sessionOptions: Map[String, String],
      onnxModelPath: Option[String] = None): (OrtSession, OrtEnvironment) =
    this.synchronized {
      val modelPath = onnxModelPath.getOrElse {
        throw new UnsupportedOperationException("onnxModelPath not defined")
      }
      val env = OrtEnvironment.getEnvironment()
      val sessionOptionsObject = if (sessionOptions.isEmpty) {
        new SessionOptions()
      } else {
        mapToSessionOptionsObject(sessionOptions)
      }
      val session = withClosingResource(sessionOptionsObject) { options =>
        env.createSession(modelPath, options)
      }
      (session, env)
    }

  /** Loads an ONNX model, along with any weight files its graph refers to.
    *
    * @param dataFileSuffix
    *   Not used: the graph itself says what its weight files are called.
    */
  def read(
      sparkSession: SparkSession,
      modelPath: String,
      zipped: Boolean = true,
      useBundle: Boolean = false,
      modelName: String = "model",
      dataFileSuffix: Option[String] = Some("_data"),
      onnxFileSuffix: Option[String] = None): OnnxWrapper = {
    // get parent directory of onnx file if modelPath is a file
    val parentDir = if (zipped) new File(modelPath).getAbsoluteFile.getParentFile else modelPath
    readWithData(sparkSession, modelPath, zipped, useBundle, modelName, onnxFileSuffix) { name =>
      Paths.get(parentDir.toString, name).toFile
    }
  }

  /** @param dataFile
    *   Where to find, on the local disk, the weight file with the given name
    */
  private[onnx] def readWithData(
      sparkSession: SparkSession,
      modelPath: String,
      zipped: Boolean,
      useBundle: Boolean,
      modelName: String,
      onnxFileSuffix: Option[String])(dataFile: String => File): OnnxWrapper = {
    // 1. Create tmp folder
    val tmpFolder = Files
      .createTempDirectory(UUID.randomUUID().toString.takeRight(12) + "_onnx")
      .toAbsolutePath
      .toString

    try { // make sure to delete tmp folder

      // 2. Unpack archive
      val randomSuffix = generateRandomSuffix(onnxFileSuffix)
      val folder =
        if (zipped)
          ZipArchiveUtil.unzip(new File(modelPath), Some(tmpFolder), randomSuffix)
        else
          modelPath

      val onnxFile =
        if (useBundle) Paths.get(modelPath, s"$modelName.onnx").toFile
        else Paths.get(folder, new File(folder).list().head).toFile

      // 3. Register the files. SparkFiles is shared by the whole session, and a second file with
      // the same name but other contents breaks every later job, so each gets a unique name.
      val uniquePrefix = LoadExternalModel.generateRandomString(10)
      def register(file: File): String = {
        val uniqueName = s"${uniquePrefix}_${file.getName}"
        val staged = linkOrCopy(file.toPath, Paths.get(tmpFolder, uniqueName))
        sparkSession.sparkContext.addFile(staged.toString)
        uniqueName
      }

      val externalDataFiles = externalDataNames(onnxFile)
        .map(name => name -> dataFile(name))
        .collect { case (name, file) if file.isFile => name -> register(file) }
        .toMap

      // an unpacked model already has a unique name
      val onnxFileName =
        if (zipped) {
          sparkSession.sparkContext.addFile(onnxFile.toString)
          onnxFile.getName
        } else register(onnxFile)

      // 4. return OnnxWrapper
      val onnxWrapper = new OnnxWrapper(Some(onnxFileName), None)
      onnxWrapper.externalDataFiles = externalDataFiles
      onnxWrapper

    } finally {
      import org.apache.commons.io.FileUtils
      try { // don't delete immediately, executors will use models
        FileUtils.forceDeleteOnExit(new File(tmpFolder))
      } catch {
        case e: Exception => // ignored
      }
    }
  }

  /** A hard link costs no disk space, which matters for weights of several GB. */
  private def linkOrCopy(from: Path, to: Path): Path =
    Try(Files.createLink(to, from.toRealPath())).getOrElse(Files.copy(from, to))

  /** The names of the weight files a graph refers to.
    *
    * In the ONNX format these are protobuf key/value entries with the key "location", so this
    * looks for the bytes of that key and reads the value after it. Names with a folder in them
    * are left out: the files are read from, and saved to, the model's own folder only.
    */
  private[onnx] def externalDataNames(graph: File): Seq[String] = {
    val key = "\n\blocation\u0012".getBytes(StandardCharsets.US_ASCII)
    val step = 1 << 20
    // Windows overlap, so that an entry is always whole in the window it starts in.
    val window = new Array[Byte](step + 1024)
    val names = mutable.LinkedHashSet.empty[String]

    val file = new RandomAccessFile(graph, "r")
    try {
      var offset = 0L
      while (offset < file.length()) {
        file.seek(offset)
        val size = math.min(window.length.toLong, file.length() - offset).toInt
        file.readFully(window, 0, size)

        var i = 0
        while (i < math.min(step, size - key.length - 1)) {
          if (window(i) == key(0) && key.indices.forall(k => window(i + k) == key(k))) {
            // the length is a varint: one byte below 128, two for the longest file names
            val at = i + key.length
            val (length, start) =
              if (window(at) >= 0) (window(at).toInt, at + 1)
              else ((window(at) & 0x7f) | (window(at + 1) << 7), at + 2)
            if (length > 0 && start + length <= size)
              names += new String(window, start, length, StandardCharsets.UTF_8)
          }
          i += 1
        }
        offset += step
      }
    } finally file.close()

    names.toSeq.filter(name => !name.exists("/\\".contains(_)) && name != "." && name != "..")
  }

  private def generateRandomSuffix(fileSuffix: Option[String]): Option[String] = {
    val randomSuffix = Some(LoadExternalModel.generateRandomString(10))
    Some(s"${randomSuffix.get}${fileSuffix.getOrElse("")}")
  }

  private def mapToSessionOptionsObject(sessionOptions: Map[String, String]): SessionOptions = {
    val providers = OrtEnvironment.getAvailableProviders
    if (providers.toArray.map(x => x.toString).contains("CUDA")) {
      mapToCUDASessionConfig(sessionOptions)
    } else mapToCPUSessionConfig(sessionOptions)
  }

  private def mapToCUDASessionConfig(sessionOptionsMap: Map[String, String]): SessionOptions = {

    logger.info("Using CUDA")
    println("Using CUDA")
    // it seems there is no easy way to use multiple GPUs
    // at least not without using multiple threads
    // TODO: add support for multiple GPUs

    val gpuDeviceId = sessionOptionsMap(ConfigHelper.onnxGpuDeviceId).toInt
    logger.info(s"ONNX session option gpuDeviceId=$gpuDeviceId")

    // Runtime-only configuration is intentionally lazy: normal CUDA registration must happen
    // before preload properties are parsed or any filesystem discovery begins.
    lazy val preloadConfig = cudaPreloadConfig()
    CudaProviderRecovery.configure(
      preloadConfig.mode,
      () => new OrtSession.SessionOptions(),
      sessionOptions => addCUDAProvider(sessionOptions, gpuDeviceId),
      () => NativeLibraryPreloader.preload(preloadConfig))
  }

  private def addCUDAProvider(sessionOptions: SessionOptions, gpuDeviceId: Int): Unit = {
    withClosingResource(new OrtCUDAProviderOptions(gpuDeviceId)) { cudaOptions =>
      sessionOptions.addCUDA(cudaOptions)
    }
  }

  private[onnx] def withClosingResource[T <: AutoCloseable, R](resource: T)(
      operation: T => R): R = {
    var operationFailure: Throwable = null
    var operationResult: R = null.asInstanceOf[R]
    var operationCompleted = false
    try {
      operationResult = operation(resource)
      operationCompleted = true
      operationResult
    } catch {
      case error: Throwable =>
        operationFailure = error
        throw error
    } finally {
      try resource.close()
      catch {
        case closeFailure: Throwable =>
          if (operationFailure != null) operationFailure.addSuppressed(closeFailure)
          else {
            if (operationCompleted)
              operationResult match {
                case resultResource: AutoCloseable
                    if !(resultResource.asInstanceOf[AnyRef] eq resource.asInstanceOf[AnyRef]) =>
                  try resultResource.close()
                  catch {
                    case resultCloseFailure: Throwable =>
                      closeFailure.addSuppressed(resultCloseFailure)
                  }
                case _ =>
              }
            throw closeFailure
          }
      }
    }
  }

  private[onnx] def withCloseOnFailure[T <: AutoCloseable, R](resource: T)(operation: T => R): R =
    try operation(resource)
    catch {
      case operationFailure: Throwable =>
        try resource.close()
        catch { case closeFailure: Throwable => operationFailure.addSuppressed(closeFailure) }
        throw operationFailure
    }

  private[onnx] def cudaPreloadConfig(): NativeLibraryPreloader.PreloadConfig = {
    def runtimeValue(key: String): String =
      SparkSession.getActiveSession
        .orElse(SparkSession.getDefaultSession)
        .flatMap(_.conf.getOption(key))
        .orElse(Option(SparkEnv.get).flatMap(_.conf.getOption(key)))
        .orElse(Option(System.getProperty(key)))
        .orNull

    val modeValue = runtimeValue(ConfigHelper.onnxCudaPreloadMode)
    val modeOnly = NativeLibraryPreloader.PreloadConfig.parse(modeValue, null)
    if (modeOnly.mode == NativeLibraryPreloader.Off) modeOnly
    else
      NativeLibraryPreloader.PreloadConfig.parse(
        modeValue,
        runtimeValue(ConfigHelper.onnxCudaPreloadPaths))
  }

  private def mapToCPUSessionConfig(sessionOptionsMap: Map[String, String]): SessionOptions = {

    val defaultExecutionMode = ExecutionMode.SEQUENTIAL
    val defaultOptLevel = OptLevel.ALL_OPT

    def getOptLevel(optLevel: String): OptLevel = {
      Try(OptLevel.valueOf(optLevel)) match {
        case Success(value) => value
        case Failure(_) => {
          logger.warn(
            s"Error while getting OptLevel, using default value: ${defaultOptLevel.name()}")
          defaultOptLevel
        }
      }
    }

    def getExecutionMode(executionMode: String): ExecutionMode = {
      Try(ExecutionMode.valueOf(executionMode)) match {
        case Success(value) => value
        case Failure(_) => {
          logger.warn(
            s"Error while getting Execution Mode, using default value: ${defaultExecutionMode.name()}")
          defaultExecutionMode
        }
      }
    }

    logger.info("Using CPUs")
    println("Using CPUs")
    // TODO: the following configs can be tested for performance
    // However, so far, they seem to be slower than the ones used
    // opts.setIntraOpNumThreads(Runtime.getRuntime.availableProcessors())
    // opts.setMemoryPatternOptimization(true)
    // opts.setCPUArenaAllocator(false)

    val intraOpNumThreads = sessionOptionsMap(ConfigHelper.onnxIntraOpNumThreads).toInt
    val optimizationLevel = getOptLevel(sessionOptionsMap(ConfigHelper.onnxOptimizationLevel))
    val executionMode = getExecutionMode(sessionOptionsMap(ConfigHelper.onnxExecutionMode))

    withCloseOnFailure(new OrtSession.SessionOptions()) { sessionOptions =>
      logger.info(s"ONNX session option intraOpNumThreads=$intraOpNumThreads")
      sessionOptions.setIntraOpNumThreads(intraOpNumThreads)
      logger.info(s"ONNX session option optimizationLevel=$optimizationLevel")
      sessionOptions.setOptimizationLevel(optimizationLevel)
      logger.info(s"ONNX session option executionMode=$executionMode")
      sessionOptions.setExecutionMode(executionMode)
      sessionOptions
    }
  }

  case class EncoderDecoderWrappers(
      encoder: OnnxWrapper,
      decoder: OnnxWrapper,
      decoderWithPast: OnnxWrapper)

  case class DecoderWrappers(decoder: OnnxWrapper)

  case class EncoderDecoderWithoutPastWrappers(encoder: OnnxWrapper, decoder: OnnxWrapper)

}
