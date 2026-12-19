# Running a local model with Ollama

## What Ollama is

Ollama is a small server that downloads open models and serves them over a local
HTTP API on port 11434. Once it is running, any program on the same machine can
send a prompt to `http://localhost:11434` and get an answer back. Nothing leaves
the laptop, which is why the course uses it: it works offline and costs nothing.

## Installing on Windows

Download the installer from ollama.com/download and run it. The installer starts
the server automatically and adds an Ollama icon to the notification area. After
installation, open PowerShell and check that the command exists:

    ollama --version

If Windows says the command is not recognized, close PowerShell, open it again,
and retry. The installer updates the PATH but already-open terminals do not see
the change.

## Pulling a model

A model has to be downloaded once before it can be used:

    ollama pull qwen2.5:3b

The download is about 1.9 GB. After that the model is cached locally and the
same command is instant. `ollama list` shows everything installed.

## Choosing a model for your hardware

The rough rule is that a model needs its parameter count in memory, plus a bit
for the context window:

| Model | Download | RAM needed | Fits on |
| --- | --- | --- | --- |
| qwen2.5:0.5b | 0.4 GB | about 2 GB | any laptop |
| qwen2.5:1.5b | 1.0 GB | about 3 GB | 8 GB laptop |
| qwen2.5:3b | 1.9 GB | about 4 GB | 8 GB laptop |
| qwen2.5:7b | 4.7 GB | about 8 GB | 16 GB laptop |
| llama3.1:8b | 4.9 GB | about 9 GB | 16 GB laptop |

For this course the recommended default is qwen2.5:3b. On an 8 GB laptop with no
GPU it answers a short question in roughly 5 to 15 seconds. A 7B model on the
same machine is noticeably better at following instructions but may swap memory
and take three times as long.

Small models under about 2B parameters often fail at tool calling: they emit the
tool call as plain text instead of using the structured format, or they forget
the tool result. If tool calling misbehaves, try 3b or larger.

## Useful commands

    ollama serve           # start the server manually (Windows usually does this)
    ollama list            # installed models
    ollama pull <model>    # download or update a model
    ollama rm <model>      # delete a model to free disk space
    ollama run <model>     # chat with a model in the terminal

## Troubleshooting

Connection refused on port 11434 means the server is not running. Start it with
`ollama serve` in a separate terminal and leave that window open.

"model not found" means the model name in the configuration does not match what
is installed. Run `ollama list` and copy the exact name, including the tag.

Very slow first answer is normal: the model is being loaded into RAM. Ollama
keeps it resident for a few minutes, so the second question is much faster.

If the laptop becomes unresponsive, the model is too large for the available
memory. Use a smaller tag, and close the browser tabs.
