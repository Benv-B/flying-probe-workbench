Option Explicit

' Start existing Pi services and open one workbench; no motion or homing.
Dim shell, fs, noOpen, arg, sshPath, command, result, req, ready, i
Set shell = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
noOpen = False
For Each arg In WScript.Arguments
  If LCase(arg) = "/noopen" Then noOpen = True
Next

Sub Fail(message)
  If noOpen Then
    WScript.Echo message
  Else
    MsgBox message, vbExclamation, "Probe workbench"
  End If
  WScript.Quit 1
End Sub

sshPath = shell.ExpandEnvironmentStrings("%WINDIR%\System32\OpenSSH\ssh.exe")
If Not fs.FileExists(sshPath) Then Fail "Windows OpenSSH was not found."
command = """" & sshPath & """ -T -o BatchMode=yes -o ConnectTimeout=6 pi-ip ""~/flying_probe_vision/run_workbench.sh start"""
result = shell.Run(command, 0, True)
If result <> 0 Then Fail "Unable to start the Raspberry Pi services. Check power and the pi-ip SSH connection."

ready = False
For i = 1 To 8
  On Error Resume Next
  Set req = CreateObject("MSXML2.ServerXMLHTTP.6.0")
  req.setTimeouts 1000, 1000, 2000, 2000
  req.setProxy 1
  req.open "GET", "http://10.10.103.50:5000/api/workbench/state", False
  req.send
  If Err.Number = 0 Then ready = (req.status = 200)
  Err.Clear
  On Error GoTo 0
  If ready Then Exit For
  WScript.Sleep 500
Next
If Not ready Then Fail "The workbench is not responding at http://10.10.103.50:5000/"
If noOpen Then
  WScript.Echo "Workbench ready: http://10.10.103.50:5000/"
Else
  shell.Run "http://10.10.103.50:5000/", 1, False
End If
