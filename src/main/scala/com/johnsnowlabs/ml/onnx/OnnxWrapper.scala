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
import org.apache.spark.{SparkContext, SparkEnv, SparkFiles}
import org.apache.spark.sql.SparkSession
import org.slf4j.{Logger, LoggerFactory}

import java.io._
import java.nio.file.{Files, Paths}
import java.util.UUID
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.concurrent.{Await, Future}
import scala.jdk.CollectionConverters._
import scala.util.{Failure, Success, Try}

class OnnxWrapper(var modelFileName: Option[String] = None, var dataFileDirectory: Option[String])
    extends Serializable {

  /** For Deserialization */
  def this() = {
    this(null, null)
  }

  // Important for serialization on none-kyro serializers
  @transient private var cachedSession: OnnxWrapper.SessionState = _

  private[onnx] def isOpen: Boolean = cachedSession != null

  def getSession(onnxSessionOptions: Map[String, String]): (OrtSession, OrtEnvironment) = {
    val state = getSessionWithInferenceGuard(onnxSessionOptions)
    (state.session, state.environment)
  }

  /** The lock and provider evidence belong to the cached session, not to an annotator instance.
    * An unknown/default configuration is never certified CPU-only.
    */
  private[johnsnowlabs] def getSessionWithInferenceGuard(
      onnxSessionOptions: Map[String, String]): OnnxWrapper.SessionState =
    this.synchronized {
      if (cachedSession == null) {
        val modelFilePath = if (modelFileName.isDefined) {
          SparkFiles.get(modelFileName.get)
        } else {
          throw new UnsupportedOperationException("modelFileName not defined")
        }

        val (session, env, cpuOnly) =
          loadSessionWithProvider(onnxSessionOptions, modelFilePath)
        cachedSession = OnnxWrapper.SessionState(session, env, cpuOnly, new Object)
      }
      cachedSession
    }

  protected def loadSessionWithProvider(
      options: Map[String, String],
      modelFilePath: String): (OrtSession, OrtEnvironment, Boolean) =
    OnnxWrapper.withSafeOnnxModelLoaderAndProvider(options, Some(modelFilePath))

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

  OnnxNativeLibraries.ensure()

  /** For each `SparkContext`, the file size registered under each basename via
    * `SparkContext.addFile`. Used to distinguish "the same model reloaded" (safe to skip
    * re-adding) from "a different file that happens to share our basename" (must not be silently
    * treated as the same file).
    */
  private val addedFilesPerContext: java.util.Map[SparkContext, java.util.Map[String, Long]] =
    new java.util.WeakHashMap[SparkContext, java.util.Map[String, Long]]()

  /** `SparkContext.addFile` only allows a given basename to be registered once: on Spark 4.x,
    * re-adding a different file under a basename that's already registered throws (Spark 3.x only
    * warned and silently kept the first copy). Large ONNX models split their weights into an
    * external `.onnx_data` file whose exact name is embedded in the graph itself (onnxruntime
    * looks it up by that name, relative to the `.onnx` file, inside Spark's flat SparkFiles
    * directory) — so the basename can't be changed to dodge the collision without breaking that
    * lookup.
    *
    * Instead, track the file size registered per basename per `SparkContext`. If the same
    * basename is requested again with a matching size, skip re-adding it — this is what happens
    * when the same model gets loaded more than once in a session (e.g. `loadSavedModel` called
    * twice, or the standard save-then-reload pattern), and a size check is enough to catch that
    * without paying for a full content comparison on every load. If the size differs, this is a
    * genuinely different file that happens to share a basename (e.g. two unrelated models both
    * using the default "model.onnx" name) — in that case we deliberately do *not* silently skip,
    * since that could serve one model's weights under another model's name with no error at all.
    * We let the real `addFile` call happen so Spark's own mismatch check fails loudly instead.
    *
    * Note for callers/tests: actually triggering that loud-failure path (calling `sc.addFile`
    * with a basename that's already registered under different content) leaves the `SparkContext`
    * broken for the rest of its life, not just for this basename — Spark records the new file's
    * URI in its own dependency map *before* the fetch that validates the content runs, and every
    * task on this `SparkContext` re-syncs *all* registered dependencies on every run regardless
    * of relevance, so that one dangling bad entry makes every subsequent task on this
    * `SparkContext`, unrelated ones included, fail forever with the same error. Don't exercise
    * this path against a long-lived/shared `SparkContext` (e.g. `ResourceHelper.spark` in a test
    * suite) — use [[wouldSkipAddFile]] to test the decision without paying that price.
    *
    * @param link
    *   whether the file is never modified in place, so local mode can link it instead of copying
    */
  private def addFileOnce(
      sparkSession: SparkSession,
      path: String,
      link: Boolean = false): Unit = {
    val sc = sparkSession.sparkContext
    val basename = new File(path).getName
    val size = new File(path).length()
    if (wouldSkipAddFile(sc, basename, size)) {
      logger.info(
        s"Skipping SparkContext.addFile for '$basename': a file with this name and size was " +
          "already registered on this SparkContext (expected when reloading the same model).")
    } else if (!(link && sc.isLocal && linkToSparkFiles(path))) {
      sc.addFile(path)
    }
  }

  /** In local mode there are no executors to send the file to, so a hard link does the job of
    * `addFile` without copying the model. Not possible across file systems.
    */
  private def linkToSparkFiles(path: String): Boolean =
    Try {
      val file = new File(path)
      Files.createLink(Paths.get(SparkFiles.getRootDirectory(), file.getName), file.toPath)
    }.isSuccess

  /** The decision half of [[addFileOnce]], isolated so it can be exercised without ever calling
    * the real `sc.addFile` (see the warning above about what that does to `sc` on a mismatch).
    * Returns true if a file with this basename and size is already registered on `sc` — i.e. the
    * caller should skip re-adding it.
    */
  private[onnx] def wouldSkipAddFile(sc: SparkContext, basename: String, size: Long): Boolean =
    this.synchronized {
      val registeredSizes = addedFilesPerContext.computeIfAbsent(
        sc,
        (_: SparkContext) => new java.util.concurrent.ConcurrentHashMap[String, Long]())
      val previousSize = Option(registeredSizes.putIfAbsent(basename, size)).map(_.longValue())
      previousSize.contains(size)
    }

  private[johnsnowlabs] final case class SessionState(
      session: OrtSession,
      environment: OrtEnvironment,
      cpuOnlyConfigured: Boolean,
      inferenceLock: Object)

  private[onnx] def withSafeOnnxModelLoader(
      sessionOptions: Map[String, String],
      onnxModelPath: Option[String] = None): (OrtSession, OrtEnvironment) = {
    val (session, env, _) = withSafeOnnxModelLoaderAndProvider(sessionOptions, onnxModelPath)
    (session, env)
  }

  private[onnx] def withSafeOnnxModelLoaderAndProvider(
      sessionOptions: Map[String, String],
      onnxModelPath: Option[String] = None): (OrtSession, OrtEnvironment, Boolean) = {
    val modelPath = onnxModelPath.getOrElse {
      throw new UnsupportedOperationException("onnxModelPath not defined")
    }

    def createSession(): (OrtSession, OrtEnvironment, Boolean) = {
      val env = OrtEnvironment.getEnvironment()
      val (sessionOptionsObject, cpuOnly) = if (sessionOptions.isEmpty) {
        (new SessionOptions(), false)
      } else {
        mapToSessionOptionsObject(sessionOptions)
      }
      val session = withClosingResource(sessionOptionsObject) { options =>
        env.createSession(modelPath, options)
      }
      (session, env, cpuOnly)
    }

    // one session at a time outside local mode, and with CUDA, whose provider may load native
    // libraries
    if (!OnnxNativeLibraries.isLocalMode ||
      OrtEnvironment.getAvailableProviders.asScala.exists(_.toString == "CUDA"))
      this.synchronized(createSession())
    else createSession()
  }

  /** Opens the sessions of a model with several graphs at the same time, in local mode. A session
    * that fails to open is left to the `getSession` call that needs it.
    */
  private[johnsnowlabs] def openSessions(
      wrappers: Seq[OnnxWrapper],
      onnxSessionOptions: Map[String, String]): Unit = {
    val closed = wrappers.filterNot(_.isOpen)
    if (closed.size > 1 && OnnxNativeLibraries.isLocalMode)
      closed
        .map(wrapper => Future(wrapper.getSession(onnxSessionOptions)))
        .foreach(Await.ready(_, Duration.Inf))
  }

  def read(
      sparkSession: SparkSession,
      modelPath: String,
      zipped: Boolean = true,
      useBundle: Boolean = false,
      modelName: String = "model",
      dataFileSuffix: Option[String] = Some("_data"),
      onnxFileSuffix: Option[String] = None): OnnxWrapper = {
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
        if (useBundle) Paths.get(modelPath, s"$modelName.onnx").toString
        else Paths.get(folder, new File(folder).list().head).toString

      var onnxDataFile: File = null

      // see if the onnx model has a .onnx_data file
      // get parent directory of onnx file if modelPath is a file
      val parentDir = if (zipped) Paths.get(modelPath).getParent.toString else modelPath

      val onnxDataFileExist: Boolean = {
        if (onnxFileSuffix.isDefined && dataFileSuffix.isDefined) {
          var modelNameWithoutSuffix = modelName.replace(".onnx", "")
          val onnxDataFilePath =
            s"${onnxFileSuffix.get}_$modelNameWithoutSuffix${dataFileSuffix.get}"
          onnxDataFile = Paths.get(parentDir, onnxDataFilePath).toFile
          onnxDataFile.exists()
        } else false
      }

      if (onnxDataFileExist) {
        addFileOnce(sparkSession, onnxDataFile.toString, link = zipped)
      }

      addFileOnce(sparkSession, onnxFile, link = zipped)

      val onnxFileName = Some(new File(onnxFile).getName)
      val dataFileDirectory = if (onnxDataFileExist) Some(onnxDataFile.toString) else None
      // return OnnxWrapper
      new OnnxWrapper(onnxFileName, dataFileDirectory)

    } finally {
      import org.apache.commons.io.FileUtils
      try { // don't delete immediately, executors will use models
        FileUtils.forceDeleteOnExit(new File(tmpFolder))
      } catch {
        case e: Exception => // ignored
      }
    }
  }

  /** Reads a model saved on the local disk without copying it, or None if that isn't possible.
    *
    * @param dataFile
    *   the file with the model's weights, if they are not in the graph
    */
  private[onnx] def readCached(
      sparkSession: SparkSession,
      zipFile: File,
      dataFile: Option[File]): Option[OnnxWrapper] =
    OnnxModelCache.get(zipFile).map { graph =>
      (dataFile.toSeq :+ graph).foreach(file =>
        addFileOnce(sparkSession, file.getPath, link = true))
      new OnnxWrapper(Some(graph.getName), dataFile.map(file => SparkFiles.get(file.getName)))
    }

  private def generateRandomSuffix(fileSuffix: Option[String]): Option[String] = {
    val randomSuffix = Some(LoadExternalModel.generateRandomString(10))
    Some(s"${randomSuffix.get}${fileSuffix.getOrElse("")}")
  }

  private def mapToSessionOptionsObject(
      sessionOptions: Map[String, String]): (SessionOptions, Boolean) = {
    val providers = OrtEnvironment.getAvailableProviders
    if (providers.toArray.map(x => x.toString).contains("CUDA")) {
      (mapToCUDASessionConfig(sessionOptions), false)
    } else (mapToCPUSessionConfig(sessionOptions), true)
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
