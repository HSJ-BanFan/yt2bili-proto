# yt2bili-proto

A video localization and Bilibili publishing pipeline that turns source videos into dubbed, subtitled, and platform-ready releases.

## Language

### Configuration & Identity

**Style Profile**:
A reusable, account-independent bundle of production aesthetics and localization conventions—voice, pacing elasticity, audio mix, subtitle look, tone card, and cover layout—tailored to a video genre.
_Avoid_: Preset, template, video config

**Channel**:
A publishing identity and destination policy—credentials reference, copyright declaration, taxonomy allowlist, collection routing, and visibility rules—kept orthogonal to production style.
_Avoid_: Account, publish profile, target config

**Tone Card**:
The structured editorial identity within a Style Profile—domain, persona, glossary stance, kept acronyms, and style rules—that steers localization without altering structural translation invariants.
_Avoid_: System prompt, translation prompt

**Glossary Pack**:
A reusable, Job-independent collection of curated terminology rules—kept terms, canonical localizations, visual notes, and aliases—composed by domain to seed a Job's Glossary before automatic discovery.
_Avoid_: Custom dictionary, seed list, global glossary

### Production & Timeline

**Job**:
One end-to-end localization and publishing workspace for a single source video.
_Avoid_: Task, project, run

**Chunk**:
A bounded time slice of a source video whose edges are snapped to speech, silence, and visual cuts for independent processing and stitching.
_Avoid_: Segment, slice, clip

**Cue**:
A single timed spoken utterance aligned between source speech, localized script, dubbed audio, and rendered subtitles.
_Avoid_: Subtitle line, utterance, sentence

**Source Caption Track**:
An optional platform-provided or sidecar source-language caption stream—explicitly distinguished between human-authored and platform auto-generated provenance—used as read-only textual reference alongside local acoustic transcription without replacing acoustic timing authority.
_Avoid_: External subtitle, reference SRT, auto caption

**Glossary**:
A Job-wide frozen terminology contract specifying how key domain terms are kept, localized, or annotated consistently across all Chunks.
_Avoid_: Term list, dictionary, vocabulary

**Subtitle Variant**:
An explicit rendered output form of a dubbed video—single-language Chinese, bilingual, or clean unsubtitled—identified distinctly across Chunks and stitched output.
_Avoid_: Sub mode, bilingual flag

**Timeline Map**:
The authoritative correspondence across source time, Chunk-local time, stitched output time, and platform playback seconds for a Job.
_Avoid_: Offset table, timestamp map

**Job Manifest**:
The stage index and cross-session lifecycle record of a Job, tracking execution state and external publishing status while deferring freshness checks to actual inputs on disk.
_Avoid_: State file, checkpoint, progress log

### Agent Control & Publishing

**Agent Context Pack**:
A compact, self-contained semantic and visual digest of a Job plus cached platform constraints, sized for any external coding agent to plan publishing assets without reading raw transcripts.
_Avoid_: Summary dump, prompt context

**Publish Plan**:
The editable release metadata contract—title, description, tags, dynamic post, taxonomy, source attribution, and collection target—validated locally before any external submission.
_Avoid_: Upload metadata, release config

**Native Chapter**:
A condensed progress-bar chapter segment conforming to platform count, duration, and title-width limits, submitted only after a release becomes public.
_Avoid_: Progress bar tag, viewpoint

**Seek Directory**:
The full-granularity timestamp index posted as a pinned comment so viewers can jump directly to every topic when platform descriptions do not linkify timestamps.
_Avoid_: Comment chapters, timestamp comment

**Visibility Gate**:
The explicit authorization boundary separating private test uploads from public release and public-only post-publish enrichment.
_Avoid_: Publish lock, private mode

**Publish Receipt**:
The audited record of a submitted release and its verified post-publish state—platform identifiers, taxonomy, visibility, collection placement, live chapters, and pinned Seek Directory.
_Avoid_: Upload log, submission result
