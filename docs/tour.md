# A tour of the code

Read this first; [Internals](internals.md) holds the rules. This page follows
one chat request from the socket to its last token, then a start, and names
the function that takes each step.

Two processes serve a model. The server (`server/`, Python) speaks HTTP and
knows chats, tools and text. The engine (`runtime/`, C++ and Metal) knows
tokens and runs the model. They exchange frames over the engine's stdin and
stdout, which `server/protocol.py` and `runtime/engine/Protocol.hpp` define.

## A request

1. `FrontendServer` (`server/server.py`) gives the connection a slot and, once
   a request arrives on it, a thread (`server/connections.py`).
   `FrontendHandler.do_POST` finds the path in `ROUTES`, admits the request and
   reads its body.
2. The route's handler, here `post_chat` (`server/dialects/openai.py`), returns
   a `Job` and the function that will answer with its output. Each API has a
   module there; Messages and Responses turn their bodies into Chat bodies.
3. `Frontend.prepare` (`server/frontend.py`) makes the job: `_prepare_prompt`
   checks messages, tools and formats, `_render_prompt` renders the chat
   template, encodes it and decodes images, and `chat_job` compiles a grammar
   where the output is constrained and sets the limits.
4. `NativeBackend.submit` (`server/backend.py`) keeps the request until its
   end, and `MultiplexedRuntime.submit` (`server/runtime.py`) writes a
   `Request` frame.
5. In the engine `FdTransport` (`runtime/engine/FdTransport.hpp`) reads stdin on
   a thread of its own. `FdTransport::run` is the loop, whose thread runs the
   steps up to 11. `NativeRuntime::receive` (`runtime/engine/NativeRuntime.hpp`)
   parses the frame, and `Engine::submit` (`runtime/engine/Engine.hpp`) queues
   the request with the scheduler.
6. The loop calls `Engine::tick` whenever something changed: input, the end of
   a command, a timer. A tick takes the results of the command that ended, or
   admits requests, plans the next command and submits it. One command is in
   flight at a time.
7. `Engine::admit` gives a queued request a lane. `Cache::lookup`
   (`runtime/engine/Cache.hpp`) finds how much of the prompt a cached state
   covers, `Runtime::begin` (`runtime/model/Runtime.hpp`) takes the lane's
   buffers and `Cache::restoreRequest` the blocks up to that state. A request
   that memory refuses waits and tries again
   (`runtime/engine/EngineMemory.cpp`).
8. `Scheduler::next` (`runtime/engine/Scheduler.hpp`) returns a `BatchPlan`:
   rows of some lanes' prompts, or a decode cycle. `Engine::prepare` takes the
   pages and state buffers it needs, `Runtime::submit` encodes it and
   `Scheduler::commit` books it.
9. `Runtime::prefillAsync` and `Runtime::decodeAsync`
   (`runtime/model/Runtime.cpp`) fill a `CommandGraph`
   (`runtime/metal/CommandGraph.hpp`). The target
   (`runtime/model/QwenTarget.hpp`, the base class of every family's) adds its
   layers through the operators of `runtime/ops/`, which choose the kernels.
   `MetalBackend` (`runtime/metal/MetalBackend.hpp`) commits the command, and
   its completion wakes the loop.
10. A decode cycle has the draft propose tokens, the target verify them in one
    pass and the lane retain those it accepts, so a cycle yields one token or
    several.
11. `Engine::apply` checks the results, publishes KV blocks and states to the
    cache and sends the tokens: `NativeRuntime::tokens` writes a `Tokens` frame.
12. `MultiplexedRuntime._reader_loop` reads it on the server's reader thread.
    `NativeBackend._on_event` moves the grammar on, and
    `CallbackStreamer.put_tokens` turns tokens into text on `job.events`.
13. The connection's thread waits there, in `FrontendHandler.collect`.
    `OutputReader` (`server/output.py`) tells reasoning, text and calls apart,
    and the dialect's `stream` writes each piece as an event.
14. At a stop token or the limit `Engine::finish` ends the request, sends `Done`
    and keeps the lane's last state for a follow-up. `NativeBackend._finalize`
    makes the result, from which the dialect writes the last event.

On the way the engine asks the server for token masks (`MaskRequest`) and for
the pixels of images (`PixelsRequest`), and a client that leaves cancels its
request (`Cancel`).

## A start

1. `serve` (`install/launcher.py`) locks the port, installs the model if need be
   and becomes the server's process.
2. `main` (`server/server.py`) opens the port and starts the engine
   (`MultiplexedRuntime.start`), then loads the tokenizer and the templates
   while the engine loads the weights.
3. `serveNative` (`runtime/main.mm`) opens the transport, reads the options
   (`runtime/engine/NativeArguments.hpp`) and calls `ServingRuntime::start`
   (`runtime/engine/Bootstrap.hpp`), again for a while if macOS is short of
   memory.
4. `RuntimeResources::create` (`runtime/engine/RuntimeResources.mm`) opens
   Metal, reads the files' headers (`readModelFiles`), sizes the stores of
   weights that stream from the SSD (`planStreamedMemory`), loads the weights
   (`loadModel`), plans the rest of the memory (`evaluateEngineMemoryPlan`),
   opens the SSD cache (`openDiskTier`) and builds the governor, the KV pool,
   the state buffers and the cache.
5. `createRuntime` (`runtime/model/Runtime.cpp`) makes the model's arenas, and
   `requireWarmup` runs each kind of command once, which compiles its kernels
   and measures its cost, and audits the memory.
6. `ServingRuntime::announceReady` sends `Ready`. The server checks it against
   the tokenizer, builds its `Frontend` and answers requests.

## Words

| Word | Meaning |
| --- | --- |
| lane | The place of a running request in a batch: its state buffers and its page table |
| command | What the GPU is given at once: a prefill of some lanes or a decode cycle |
| row | A token's place in a command: one of a prompt, or one that a decode cycle verifies |
| chunk, group | Up to 2,048 prompt rows; a prefill of several chunks |
| pass, unit | A prefill's run through a share of the layers, so that decode cycles run between them; what the scheduler times, a command or one pass |
| page, block | The memory of 32 tokens' keys and values; those tokens in the cache, matched by content through their parent |
| extent | A run of pages, which the KV pool allocates and frees together |
| Full, Index | A page with its keys and values; one with their search index alone, the rest on the SSD |
| Resident, Spill | A request whose KV stays in memory; one whose KV goes to the SSD cache |
| state | What a lane holds besides KV: its recurrent layers' and its draft's. A prompt resumes only where a state was kept |
| checkpoint, replay point | A state kept on the way until a later one replaces it; the one at the prompt's end, from which a follow-up resumes |
| tail | Of a state: the last pages its sliding windows read. Of a command: the next cycle's draft, which the GPU already runs |
| anchor, tree, host chain | The last token a lane retained; the rows a cycle verifies for a lane, the anchor first and each proposal after the row it follows; the proposals that come from the host, copied from the text or forced by a grammar or a spent thinking budget |
| claim, ledger, governor | Why and for whom memory is asked; the rule for who gets it; the admission of every allocation |
| floor | What a pool or a store keeps however short memory is |
