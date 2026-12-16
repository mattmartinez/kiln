"""Request one Colab machine and register only the endpoint returned by that request."""
import json
import pathlib
import subprocess
import sys


def main():
    scripts = pathlib.Path(sys.argv[1])
    command = [sys.executable, str(scripts / 'colab_vm.py'), 'request', *sys.argv[2:]]
    allocation = None
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            if line.startswith('REQ_OK '):
                allocation = json.loads(line[7:])
    if proc.returncode:
        return proc.returncode
    if not allocation or not allocation.get('endpoint'):
        sys.exit('Missing assignment ID. Check Colab before retrying.')
    # No model or training memory floor applies to a bare VM.
    return subprocess.call([sys.executable, str(scripts / 'restore.py'), '-n', 'kiln-g4',
                            '--accelerator', allocation['accelerator'], '--shape', allocation['shape'],
                            '--endpoint', allocation['endpoint'], '--min-vram-gib', '0'])


if __name__ == '__main__':
    sys.exit(main())
