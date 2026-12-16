#  Copyright 2017-2024 John Snow Labs
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Contains classes concerning SpeakerDiarizer."""

import re

from sparknlp.common import *


class SpeakerDiarizer(AnnotatorModel,
                       HasBatchedAnnotateAudio,
                       HasAudioFeatureProperties,
                       HasEngine):
    """Diarizes audio: labels who is speaking, when, and - optionally - what they said.

    Bundles a speech/overlap segmentation model, a speaker-embedding model, and, when a
    Whisper ASR sub-model has been bundled at load time and ``transcribe`` is ``True``, a
    transcript per turn.

    Input is ``AUDIO``. Output is ``SPEAKER``: one annotation per detected speaker turn, with
    the speaker label in ``result`` and ``begin``/``end`` in milliseconds. When transcription
    is enabled, the turn's transcript is available at ``metadata["transcript"]``.

    Transcription is off by default and entirely optional: without a bundled ASR sub-model
    (see ``loadSavedModel``'s ``asr_model_path``), or with ``transcribe`` left ``False``,
    ``SpeakerDiarizer`` only detects who spoke when. Cropping the input audio at each turn's
    ``begin``/``end`` and running the existing :class:`.WhisperForCTC` annotator over the
    crops is an equally valid alternative that avoids bundling a second model into this
    annotator's saved package.

    Pretrained models can be loaded with ``pretrained`` of the companion object:

    .. code-block:: python

        diarizer = SpeakerDiarizer.pretrained() \\
            .setInputCols(["audio_assembler"]) \\
            .setOutputCol("speakers")

    The default model is ``"speaker_diarizer_wespeaker"``, if no name is provided.

    For available pretrained models please see the `Models Hub <https://sparknlp.org/models>`__.

    ====================== ======================
    Input Annotation types Output Annotation type
    ====================== ======================
    ``AUDIO``              ``SPEAKER``
    ====================== ======================

    Parameters
    ----------
    windowDuration
        Segmentation model sliding window size, in seconds
    stepDuration
        Hop between segmentation sliding windows, in seconds
    onsetThreshold
        Speech-activity onset probability cutoff
    offsetThreshold
        Speech-activity offset probability cutoff
    minDurationOn
        Discard speech turns shorter than this (seconds)
    minDurationOff
        Join turns of the same speaker separated by a pause no longer than this (seconds), by
        default 0.5
    minSegmentDuration
        Turns shorter than this (seconds) still get a fallback embedding rather than being
        dropped
    numSpeakers
        Exact speaker count if known
    minSpeakers
        Lower bound on cluster count when numSpeakers is unset
    maxSpeakers
        Upper bound on cluster count when numSpeakers is unset
    clusteringThreshold
        Cosine-distance cutoff for agglomerative clustering, by default 0.4. It never changes
        the speaker count when numSpeakers is set. A speaker carried over from a prior state is
        matched up to 0.1 further away.
    includeOverlappedSpeakers
        Whether to add a turn for the second speaker where two people talk at once, by default
        False. Turns then overlap in time.
    crosstalkThreshold
        Stereo mode only: a channel is silenced while speech on the other one is this many
        decibels louder, by default 15. 0 turns it off.
    persistEmbeddings
        Explicit opt-in to populate each Annotation's embeddings field with its voice embedding
    transcribe
        Whether to run ASR and populate metadata["transcript"] for each turn. Needs a Whisper
        ASR sub-model bundled at load time; without one, running the annotator fails.
    asrLanguage
        Optional target language for transcription, formatted like Whisper's language tokens
        (e.g. "<|en|>")
    asrTask
        "<|transcribe|>" or "<|translate|>"
    maxAsrClipSeconds
        A turn longer than this (seconds) is transcribed in pieces, at most 30 seconds each
    persistClusterState
        Explicit opt-in to populate each Annotation's metadata with a cluster-state snapshot,
        for continuing the same session later via priorStateCol. The snapshot contains every
        speaker's average voice embedding (biometric data), even with persistEmbeddings off
    priorStateCol
        String column holding the clusterStateSnapshot each row continues from
    samplingRate
        Sampling rate of the input audio, by default 16000. Other rates are resampled
    overlapThreshold
        Mean overlap-class probability that flags a turn
    channelMode
        "mono" (run the full pipeline) or "stereo" (one speaker per input column:
        each channel's speech is detected on its own and labelled after the channel)
    maxChunkDurationSeconds
        Long audio is chunked at this size, in seconds
    chunkOverlapSeconds
        Audio context padded onto each side of an internal chunk boundary, in seconds
    maxEmbeddingClipSeconds
        A turn longer than this (seconds) is cropped before embedding

    Examples
    --------
    >>> import sparknlp
    >>> from sparknlp.base import *
    >>> from sparknlp.annotator import *
    >>> from pyspark.ml import Pipeline
    >>> audioAssembler = AudioAssembler() \\
    ...     .setInputCol("audio_content") \\
    ...     .setOutputCol("audio_assembler")
    >>> diarizer = SpeakerDiarizer.pretrained() \\
    ...     .setInputCols(["audio_assembler"]) \\
    ...     .setOutputCol("speakers")
    >>> pipeline = Pipeline().setStages([audioAssembler, diarizer])
    >>> processedAudioFloats = spark.createDataFrame([[rawFloats]]).toDF("audio_content")
    >>> result = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)
    >>> result.selectExpr("explode(speakers) as s").selectExpr(
    ...     "s.begin", "s.end", "s.result as speaker").show(truncate=False)
    """
    name = "SpeakerDiarizer"

    inputAnnotatorTypes = [AnnotatorType.AUDIO]

    # Stereo mode passes a second AUDIO column (one per channel); mono passes just the first.
    optionalInputAnnotatorTypes = [AnnotatorType.AUDIO]

    outputAnnotatorType = AnnotatorType.SPEAKER

    windowDuration = Param(Params._dummy(), "windowDuration",
                            "Segmentation model sliding window size, in seconds",
                            typeConverter=TypeConverters.toFloat)

    stepDuration = Param(Params._dummy(), "stepDuration",
                          "Hop between segmentation sliding windows, in seconds",
                          typeConverter=TypeConverters.toFloat)

    onsetThreshold = Param(Params._dummy(), "onsetThreshold",
                            "Speech-activity onset probability cutoff",
                            typeConverter=TypeConverters.toFloat)

    offsetThreshold = Param(Params._dummy(), "offsetThreshold",
                             "Speech-activity offset probability cutoff",
                             typeConverter=TypeConverters.toFloat)

    minDurationOn = Param(Params._dummy(), "minDurationOn",
                           "Discard speech turns shorter than this (seconds)",
                           typeConverter=TypeConverters.toFloat)

    minDurationOff = Param(Params._dummy(), "minDurationOff",
                           "Join turns of the same speaker separated by a pause no longer than "
                           "this (seconds)",
                           typeConverter=TypeConverters.toFloat)

    minSegmentDuration = Param(Params._dummy(), "minSegmentDuration",
                                "Turns shorter than this (seconds) still get a fallback "
                                "embedding rather than being dropped",
                                typeConverter=TypeConverters.toFloat)

    numSpeakers = Param(Params._dummy(), "numSpeakers",
                         "Exact speaker count if known",
                         typeConverter=TypeConverters.toInt)

    minSpeakers = Param(Params._dummy(), "minSpeakers",
                         "Lower bound on cluster count",
                         typeConverter=TypeConverters.toInt)

    maxSpeakers = Param(Params._dummy(), "maxSpeakers",
                         "Upper bound on cluster count",
                         typeConverter=TypeConverters.toInt)

    clusteringThreshold = Param(Params._dummy(), "clusteringThreshold",
                                 "Cosine-distance cutoff for clustering",
                                 typeConverter=TypeConverters.toFloat)

    includeOverlappedSpeakers = Param(Params._dummy(), "includeOverlappedSpeakers",
                                      "Whether to add a turn for the second speaker where two "
                                      "people talk at once",
                                      typeConverter=TypeConverters.toBoolean)

    crosstalkThreshold = Param(Params._dummy(), "crosstalkThreshold",
                               "Stereo mode: silence a channel while speech on the other is this "
                               "many dB louder, 0 to turn off",
                               typeConverter=TypeConverters.toFloat)

    persistEmbeddings = Param(Params._dummy(), "persistEmbeddings",
                               "Explicit opt-in to populate each Annotation's embeddings field "
                               "with its voice embedding",
                               typeConverter=TypeConverters.toBoolean)

    transcribe = Param(Params._dummy(), "transcribe",
                        "Whether to run ASR and populate metadata(\"transcript\")",
                        typeConverter=TypeConverters.toBoolean)

    asrLanguage = Param(Params._dummy(), "asrLanguage",
                         "Optional target language for transcription, formatted like Whisper's "
                         "language tokens (e.g. <|en|>)",
                         typeConverter=TypeConverters.toString)

    asrTask = Param(Params._dummy(), "asrTask", "<|transcribe|> or <|translate|>",
                     typeConverter=TypeConverters.toString)

    maxAsrClipSeconds = Param(Params._dummy(), "maxAsrClipSeconds",
                               "A turn longer than this (seconds) is transcribed in pieces",
                               typeConverter=TypeConverters.toFloat)

    persistClusterState = Param(Params._dummy(), "persistClusterState",
                                 "Explicit opt-in to populate each Annotation's metadata with a "
                                 "cluster-state snapshot, which contains every speaker's voice "
                                 "embedding",
                                 typeConverter=TypeConverters.toBoolean)

    priorStateCol = Param(Params._dummy(), "priorStateCol",
                          "String column holding the clusterStateSnapshot each row continues from",
                          typeConverter=TypeConverters.toString)

    overlapThreshold = Param(Params._dummy(), "overlapThreshold",
                              "Mean overlap-class probability that flags a turn",
                              typeConverter=TypeConverters.toFloat)

    channelMode = Param(Params._dummy(), "channelMode",
                         "\"mono\" or \"stereo\"",
                         typeConverter=TypeConverters.toString)

    maxChunkDurationSeconds = Param(Params._dummy(), "maxChunkDurationSeconds",
                                     "Long audio is chunked at this size, in seconds",
                                     typeConverter=TypeConverters.toFloat)

    chunkOverlapSeconds = Param(Params._dummy(), "chunkOverlapSeconds",
                                 "Audio context padded onto each side of an internal chunk "
                                 "boundary, in seconds",
                                 typeConverter=TypeConverters.toFloat)

    maxEmbeddingClipSeconds = Param(Params._dummy(), "maxEmbeddingClipSeconds",
                                     "A turn longer than this (seconds) is cropped before "
                                     "embedding",
                                     typeConverter=TypeConverters.toFloat)

    def setWindowDuration(self, value):
        """Sets the segmentation model sliding window size, in seconds."""
        return self._set(windowDuration=value)

    def setStepDuration(self, value):
        """Sets the hop between segmentation sliding windows, in seconds."""
        return self._set(stepDuration=value)

    def setOnsetThreshold(self, value):
        """Sets the speech-activity onset probability cutoff."""
        return self._set(onsetThreshold=value)

    def setOffsetThreshold(self, value):
        """Sets the speech-activity offset probability cutoff."""
        return self._set(offsetThreshold=value)

    def setMinDurationOn(self, value):
        """Sets the minimum speech turn duration, in seconds, below which turns are discarded."""
        return self._set(minDurationOn=value)

    def setMinDurationOff(self, value):
        """Sets the max gap, in seconds, below which adjacent speech runs are merged."""
        return self._set(minDurationOff=value)

    def setMinSegmentDuration(self, value):
        """Sets the minimum turn duration, in seconds, for a full-confidence embedding."""
        return self._set(minSegmentDuration=value)

    def setNumSpeakers(self, value):
        """Sets the exact speaker count, if known."""
        return self._set(numSpeakers=value)

    def setMinSpeakers(self, value):
        """Sets the lower bound on cluster count."""
        return self._set(minSpeakers=value)

    def setMaxSpeakers(self, value):
        """Sets the upper bound on cluster count."""
        return self._set(maxSpeakers=value)

    def setClusteringThreshold(self, value):
        """Sets the cosine-distance cutoff for agglomerative clustering."""
        return self._set(clusteringThreshold=value)

    def setIncludeOverlappedSpeakers(self, value):
        """Sets whether to add a second turn where two people talk at once. Output turns then
        overlap in time. The added turn has no transcript or embedding, and
        metadata["secondarySpeaker"] is "true"."""
        return self._set(includeOverlappedSpeakers=value)

    def setCrosstalkThreshold(self, value):
        """Sets, for stereo mode, how many decibels louder speech on the other channel has to be
        for this one to be silenced, which keeps the other person's leaked voice out. 0 turns it
        off."""
        return self._set(crosstalkThreshold=value)

    def setPersistEmbeddings(self, value):
        """Sets whether to populate each output Annotation's embeddings field with its voice
        embedding."""
        return self._set(persistEmbeddings=value)

    def setTranscribe(self, value):
        """Sets whether to run ASR and populate metadata["transcript"] for each turn. Needs a
        Whisper ASR sub-model bundled at load time; without one, running the annotator fails."""
        return self._set(transcribe=value)

    def setAsrLanguage(self, value):
        """Sets the language of the speech, formatted like Whisper's language tokens (e.g.
        "<|fr|>"). Unset, the bundled model's default prompt asks for English, so speech in
        another language comes out translated into English rather than transcribed."""
        if not re.fullmatch(r"<\|[a-z]{2,3}\|>", value):
            raise ValueError("asrLanguage must be a two or three letter code enclosed like <|en|>")
        return self._set(asrLanguage=value)

    def setAsrTask(self, value):
        """Sets the optional task for the bundled ASR model: "<|transcribe|>" or
        "<|translate|>"."""
        if value not in ("<|translate|>", "<|transcribe|>"):
            raise ValueError("asrTask must be either '<|translate|>' or '<|transcribe|>'")
        return self._set(asrTask=value)

    def setMaxAsrClipSeconds(self, value):
        """Sets the longest piece, in seconds, transcribed at once. Longer turns are split at
        their quietest spots and the texts joined. Whisper reads 30 seconds at a time, so higher
        values and 0 act like 30 here."""
        return self._set(maxAsrClipSeconds=value)

    def setPersistClusterState(self, value):
        """Sets whether to populate each output Annotation's metadata with a cluster-state
        snapshot, for continuing the same session later via setPriorStateCol. The snapshot
        contains every speaker's average voice embedding, even with persistEmbeddings off. That
        is biometric data: store and share it accordingly."""
        return self._set(persistClusterState=value)

    def setOverlapThreshold(self, value):
        """Sets the mean overlap-class probability, over a turn's duration, that flags it as
        overlap."""
        return self._set(overlapThreshold=value)

    def setChannelMode(self, value):
        """Sets "mono" (full pipeline) or "stereo" (one speaker per input column, each channel's
        speech detected on its own and labelled after the channel)."""
        if value not in ("mono", "stereo"):
            raise ValueError("channelMode must be 'mono' or 'stereo'")
        return self._set(channelMode=value)

    def setMaxChunkDurationSeconds(self, value):
        """Sets the chunk size for long audio, in seconds."""
        return self._set(maxChunkDurationSeconds=value)

    def setChunkOverlapSeconds(self, value):
        """Sets the audio context padded onto each side of an internal chunk boundary, in
        seconds."""
        return self._set(chunkOverlapSeconds=value)

    def setMaxEmbeddingClipSeconds(self, value):
        """Sets the turn-length cap, in seconds, applied before embedding."""
        return self._set(maxEmbeddingClipSeconds=value)

    def setPriorStateCol(self, value):
        """Sets the string column holding the cluster state each row continues from: the
        ``clusterStateSnapshot`` of an earlier call over the same session (see
        ``setPersistClusterState``). The same voice then keeps the same speaker label. A null
        or empty value starts that row from scratch.

        A chunk with no speech has no turns and so no new snapshot: keep the previous one.
        ``LightPipeline`` has no columns and always starts from scratch.
        """
        return self._set(priorStateCol=value)

    def useProfile(self, profile):
        """Sets the expected number of speakers for a common kind of recording.

        Only the defaults of ``minSpeakers`` and ``maxSpeakers`` change, so a value you set
        yourself always wins, before or after this call. Channel mode and transcription are
        never touched.

        Parameters
        ----------
        profile : str
            "call_center" (1 to 2 speakers), "meeting" (2 to 12) or "podcast" (1 to 6)
        """
        bounds = {"call_center": (1, 2), "meeting": (2, 12), "podcast": (1, 6)}
        if profile not in bounds:
            raise ValueError(
                "Unknown profile '%s'. Expected one of: call_center, meeting, podcast" % profile)
        self._setDefault(minSpeakers=bounds[profile][0], maxSpeakers=bounds[profile][1])
        return self

    @keyword_only
    def __init__(self, classname="com.johnsnowlabs.nlp.annotators.audio.SpeakerDiarizer",
                 java_model=None):
        super(SpeakerDiarizer, self).__init__(
            classname=classname,
            java_model=java_model
        )
        # A loaded model brings its own defaults (useProfile changes them), so these are only
        # for a new instance.
        if java_model is None:
            self._setDefault(
                windowDuration=10.0,
                stepDuration=1.0,
                onsetThreshold=0.5,
                offsetThreshold=0.5,
                minDurationOn=0.0,
                minDurationOff=0.5,
                minSegmentDuration=0.5,
                minSpeakers=1,
                maxSpeakers=20,
                clusteringThreshold=0.4,
                persistEmbeddings=False,
                includeOverlappedSpeakers=False,
                crosstalkThreshold=15.0,
                transcribe=False,
                persistClusterState=False,
                overlapThreshold=0.3,
                channelMode="mono",
                maxChunkDurationSeconds=300.0,
                chunkOverlapSeconds=2.0,
                maxEmbeddingClipSeconds=30.0,
                maxAsrClipSeconds=30.0,
                batchSize=1,
            )

    def _transfer_params_from_java(self):
        super(SpeakerDiarizer, self)._transfer_params_from_java()
        # useProfile changes these two defaults, and they are saved with the model. PySpark only
        # copies a Java default when Python has none, so bring the saved ones over explicitly.
        for name in ("minSpeakers", "maxSpeakers"):
            value = self._java_obj.getDefault(self._java_obj.getParam(name)).get()
            self._setDefault(**{name: value})

    @staticmethod
    def loadSavedModel(folder, spark_session, asr_model_path=None):
        """Loads a locally saved model.

        Parameters
        ----------
        folder : str
            Folder of the saved model (segmentation + embedding ONNX weights)
        spark_session : pyspark.sql.SparkSession
            The current SparkSession
        asr_model_path : str, optional
            Path to a separate directory holding a standard ``optimum-cli export onnx``-shaped
            Whisper export (same layout ``WhisperForCTC.loadSavedModel`` itself expects) to
            bundle for ASR. Bundling an ASR sub-model does not itself enable transcription:
            call ``.setTranscribe(True)`` on the returned model too.

        Returns
        -------
        SpeakerDiarizer
            The restored model
        """
        from sparknlp.internal import _SpeakerDiarizer
        jModel = _SpeakerDiarizer(folder, spark_session._jsparkSession, asr_model_path)._java_obj
        return SpeakerDiarizer(java_model=jModel)

    @staticmethod
    def pretrained(name="speaker_diarizer_wespeaker", lang="xx", remote_loc=None):
        """Downloads and loads a pretrained model.

        Parameters
        ----------
        name : str, optional
            Name of the pretrained model, by default "speaker_diarizer_wespeaker"
        lang : str, optional
            Language of the pretrained model, by default "xx"
        remote_loc : str, optional
            Optional remote address of the resource, by default None. Will use
            Spark NLPs repositories otherwise.

        Returns
        -------
        SpeakerDiarizer
            The restored model
        """
        from sparknlp.pretrained import ResourceDownloader
        return ResourceDownloader.downloadModel(SpeakerDiarizer, name, lang, remote_loc)

    @staticmethod
    def toRTTM(annotations, uri):
        """Writes one recording's speaker turns as RTTM, the standard text format diarization
        scoring tools (e.g. ``pyannote.metrics``, NIST ``md-eval``) read. Same output as the
        Scala ``RTTMExporter.toRTTM``.

        Parameters
        ----------
        annotations : list
            The turns of one recording: a row's output column from ``transform()``, or the
            output list from ``LightPipeline.fullAnnotate``. Anything with ``begin`` and ``end``
            in milliseconds and the speaker label in ``result`` works.
        uri : str
            Recording ID written in the second field of every line. No whitespace.

        Returns
        -------
        str
            One ``SPEAKER`` line per turn, times in seconds, joined with newlines. ``UNKNOWN``
            entries mark audio a model failed on, not a speaker, and are left out.

        Examples
        --------
        >>> row = result.select("id", "speakers").first()
        >>> print(SpeakerDiarizer.toRTTM(row.speakers, row.id))
        SPEAKER rec_000 1 0.270 5.990 <NA> <NA> SPEAKER_00 <NA> <NA>
        """
        if not uri or any(c.isspace() for c in uri):
            raise ValueError("uri must be non-empty with no whitespace: RTTM fields are space-separated, "
                             "got %r" % uri)
        return "\n".join(
            "SPEAKER %s 1 %.3f %.3f <NA> <NA> %s <NA> <NA>"
            % (uri, a.begin / 1000.0, max(0, a.end - a.begin) / 1000.0, a.result)
            for a in annotations if a.result != "UNKNOWN")
