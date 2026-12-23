# Keep the stable install path so an already-running shell survives upgrades.
set -g __splash_completion_source (builtin realpath -s -- (status filename))

function __splash_models
    # The helper beside the script's current target, found again each time.
    set -l helper (path dirname -- (path resolve -- $__splash_completion_source))/models
    set -l words (commandline -opc)
    test -x $helper
    and $helper '' $words[2]
end

# As in Bash and Zsh: only the value of --model, and only after `splash serve`
# or `splash generate`.
function __splash_model_value
    set -l words (commandline -opc)
    contains -- "$words[2]" serve generate
    and not string match -qr -- '^-[^=]*$' (commandline -ct)
end

function __splash_local_file_value
    set -l words (commandline -opc)
    contains -- "$words[2]" serve generate; or return 1
    contains -- -- $words[3..-1]; and return 1
    set -l files '--(model-dir|draft-model|mmproj|lora|chat-template-file|cache-dir|loop-adapter|generation-adapters|output|first-frame|last-frame|keyframe|reference|adapter)'
    string match -qr -- "^$files\$" "$words[-1]"
    or string match -qr -- "^$files=" (commandline -ct)
end

complete -c splash -f
complete -c splash -n 'test (count (commandline -opc)) -eq 1' -a 'serve generate create comfyui claude codex opencode hermes pi'
complete -c splash -n __splash_model_value -l model -x -a '(__splash_models)'
complete -c splash -n __splash_local_file_value -F
