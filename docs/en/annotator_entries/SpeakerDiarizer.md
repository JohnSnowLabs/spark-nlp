{%- capture title -%}
SpeakerDiarizer
{%- endcapture -%}

{%- capture description -%}
Diarizes audio: labels who is speaking, when, and - optionally - what they said.

Bundles a speech/overlap segmentation model, a speaker-embedding model, and agglomerative
clustering to group turns by speaker. When a Whisper ASR sub-model has been bundled at load
time and `transcribe` is set to `true`, each turn's transcript is also produced.

The audio needs to be provided as an array of mono float samples scaled to about -1.0 to 1.0.
The default sampling rate is 16000 Hz; for any other rate call `setSamplingRate` with the rate of
your audio and it is resampled. The floats carry no rate of their own, so a wrong value here
cannot be detected and gives poor results. Unscaled 16-bit integer samples are rejected.

Two channel modes are supported, set with `setChannelMode`:

* `"mono"` (default): runs the full ML pipeline (segmentation, embedding, clustering) over a
  single input column.
* `"stereo"`: assumes one speaker per input channel (two input columns, one per channel). Each
  channel goes through speech detection on its own and its turns are labelled after the
  channel (`SPEAKER_00` for the first column, `SPEAKER_01` for the second), with no clustering.
  A turn is flagged `overlap` when the other channel talks at the same time. Useful for
  call-center recordings with a dedicated channel per party. The other party usually leaks into
  each channel a little, so a channel is silenced while speech on the other is more than
  `crosstalkThreshold` decibels (default `15`) louder. Hold music or line noise is not speech
  and silences nothing. Lower it for louder leaks; raise it if a much quieter party loses words
  while both talk. `0` turns it off.

`useProfile` sets the expected number of speakers for a common kind of recording:
`"call_center"` (1 to 2), `"meeting"` (2 to 12) or `"podcast"` (1 to 6). It changes only the
defaults of `minSpeakers` and `maxSpeakers`, so values you set yourself always win. Channel mode
and transcription are not touched.

To keep the same speaker labels across pieces of one session, turn on `setPersistClusterState`,
which adds a snapshot to each result's metadata, then put that snapshot in a string column of
the next piece's row and name the column with `setPriorStateCol`. Each row continues from its own
value; an empty value starts from scratch. A piece with no speech returns no snapshot, so keep
the previous one. `LightPipeline` has no columns and always starts from scratch. The snapshot
contains the average voice embedding of every speaker, even with `persistEmbeddings` off. That is
biometric data: store and share it accordingly.

One speaker's turns separated by a pause of up to `minDurationOff` seconds (default `0.5`) are
joined into one, so a sentence with a short breath in it stays together and is transcribed as a
whole. A joined turn is never longer than `maxAsrClipSeconds`. Someone who talks longer than that
without a pause still gets one turn, transcribed in pieces.

One turn covers any stretch of audio, so where two people talk at once only one of them is
named. `setIncludeOverlappedSpeakers(true)` adds a second turn for the other one. Turns then
overlap in time, and the added turn has no transcript or embedding.

Automatic speaker counting can be off, mostly on long recordings and with many speakers. Someone
with under 2% of a long recording's speech can be folded into another speaker. Set `numSpeakers`
when you know the count, or `minSpeakers` to keep minor speakers.

Each output annotation is one speaker turn: the label in `result` (`SPEAKER_00`, `SPEAKER_01`,
... in order of first appearance), and `begin`/`end` in milliseconds. Its `metadata` holds:

| Key | When | Value |
|---|---|---|
| `confidence` | always | how clearly the turn belongs to its speaker, `0.0000` to `1.0000` |
| `overlap` | always | `"true"` when someone else talks at the same time |
| `overlapClasses` | mono, overlapping turns | which local speaker slots the segmentation model saw overlapping |
| `secondarySpeaker` | `includeOverlappedSpeakers` is on | `"true"` on the added turn of the second speaker |
| `channel` | always | input channel, `"0"` or `"1"` |
| `transcript` | `transcribe` is on | what was said in the turn |
| `transcriptionError` | a turn, or part of it, failed to transcribe | the error; the failed part is missing from the transcript |
| `clusterStateSnapshot` | `persistClusterState` is on | state for the `priorStateCol` of the next piece; contains voice embeddings |
| `error` | a model failed on this audio | `segmentation_failed` or `embedding_failed`; the `result` is `UNKNOWN` instead of a speaker |
| `segmentationWarning` | some analysis windows failed | how many; speech may be missing from the output |

To score or share results in the standard RTTM format, `SpeakerDiarizer.toRTTM(turns, recordingId)`
(Python) and `RTTMExporter.toRTTM(turns, recordingId)` (Scala) write one recording's turns as RTTM
text, leaving out `UNKNOWN` entries.

Transcripts are in English unless `setAsrLanguage` names the spoken language (e.g. `<|fr|>`):
the bundled Whisper model's default prompt asks for English, so speech in another language
comes out translated, not transcribed. Set `setAsrTask("<|translate|>")` to translate into
English on purpose.

Transcription is off by default and optional: with `transcribe` left `false`, `SpeakerDiarizer`
only detects who spoke when. Setting it to `true` on a model without a bundled ASR sub-model is
an error. Transcripts use greedy decoding; to control decoding, run `WhisperForCTC` on the turns. Cropping the input
audio at each turn's `begin`/`end` and running the existing `WhisperForCTC` annotator over the
crops is an equally valid alternative that avoids bundling a second model into this annotator's
saved package.

Pretrained models can be loaded with `pretrained` of the companion object:

```scala
val diarizer = SpeakerDiarizer.pretrained()
  .setInputCols("audio_assembler")
  .setOutputCol("speakers")
```

The default model is `"speaker_diarizer_wespeaker"`, if no name is provided.

For available pretrained models please see the [Models Hub](https://sparknlp.org/models).

To see more extended examples, see
[SpeakerDiarizerTest](https://github.com/JohnSnowLabs/spark-nlp/blob/master/src/test/scala/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizerTest.scala).
{%- endcapture -%}

{%- capture input_anno -%}
AUDIO
{%- endcapture -%}

{%- capture output_anno -%}
SPEAKER
{%- endcapture -%}

{%- capture python_example -%}
import sparknlp
from sparknlp.base import *
from sparknlp.annotator import *
from pyspark.ml import Pipeline

audioAssembler = AudioAssembler() \
    .setInputCol("audio_content") \
    .setOutputCol("audio_assembler")

diarizer = SpeakerDiarizer.pretrained() \
    .setInputCols(["audio_assembler"]) \
    .setOutputCol("speakers")

pipeline = Pipeline().setStages([audioAssembler, diarizer])
processedAudioFloats = spark.createDataFrame([[rawFloats]]).toDF("audio_content")
result = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)
result.selectExpr("explode(speakers) as s") \
    .selectExpr("s.begin", "s.end", "s.result as speaker").show(truncate=False)
+-----+-----+----------+
|begin|end  |speaker   |
+-----+-----+----------+
|254  |6284 |SPEAKER_00|
|7232 |11200|SPEAKER_01|
|11707|15520|SPEAKER_01|
|16809|25694|SPEAKER_02|
|26929|33373|SPEAKER_00|
|34575|37622|SPEAKER_01|
|38908|45460|SPEAKER_02|
+-----+-----+----------+
{%- endcapture -%}

{%- capture scala_example -%}
import spark.implicits._
import com.johnsnowlabs.nlp.base._
import com.johnsnowlabs.nlp.annotators._
import com.johnsnowlabs.nlp.annotators.audio.SpeakerDiarizer
import org.apache.spark.ml.Pipeline

val audioAssembler: AudioAssembler = new AudioAssembler()
  .setInputCol("audio_content")
  .setOutputCol("audio_assembler")

val diarizer: SpeakerDiarizer = SpeakerDiarizer
  .pretrained()
  .setInputCols("audio_assembler")
  .setOutputCol("speakers")

val pipeline: Pipeline = new Pipeline().setStages(Array(audioAssembler, diarizer))

val processedAudioFloats = Seq(rawFloats).toDF("audio_content")

val result = pipeline.fit(processedAudioFloats).transform(processedAudioFloats)
result.selectExpr("explode(speakers) as s")
  .selectExpr("s.begin", "s.end", "s.result as speaker").show(truncate = false)
+-----+-----+----------+
|begin|end  |speaker   |
+-----+-----+----------+
|254  |6284 |SPEAKER_00|
|7232 |11200|SPEAKER_01|
|11707|15520|SPEAKER_01|
|16809|25694|SPEAKER_02|
|26929|33373|SPEAKER_00|
|34575|37622|SPEAKER_01|
|38908|45460|SPEAKER_02|
+-----+-----+----------+
{%- endcapture -%}

{%- capture api_link -%}
[SpeakerDiarizer](/api/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizer)
{%- endcapture -%}

{%- capture python_api_link -%}
[SpeakerDiarizer](/api/python/reference/autosummary/sparknlp/annotator/audio/speaker_diarizer/index.html?highlight=speakerdiarizer#python.sparknlp.annotator.audio.speaker_diarizer.SpeakerDiarizer)
{%- endcapture -%}

{%- capture source_link -%}
[SpeakerDiarizer](https://github.com/JohnSnowLabs/spark-nlp/tree/master/src/main/scala/com/johnsnowlabs/nlp/annotators/audio/SpeakerDiarizer.scala)
{%- endcapture -%}

{% include templates/anno_template.md
title=title
description=description
input_anno=input_anno
output_anno=output_anno
python_example=python_example
scala_example=scala_example
api_link=api_link
python_api_link=python_api_link
source_link=source_link
%}
