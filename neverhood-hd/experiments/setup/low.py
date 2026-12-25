import ctypes,subprocess,sys      # runs a command at low priority, everything it starts inherits that
k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=ctypes.c_void_p; assert k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()),0x40); sys.exit(subprocess.run(sys.argv[1:]).returncode)
