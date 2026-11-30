# Export one timeline frame as a still from the running Resolve (needs External scripting = Local).
# Usage: RESOLVE_SCRIPT_API=/opt/resolve/Developer/Scripting RESOLVE_SCRIPT_LIB=/opt/resolve/libs/Fusion/fusionscript.so \
#        python3 tools/resolve_still.py /abs/out.png <timeline_frame>
# ExportCurrentFrameAsStill only works from the Color page; the script switches there and back.
import sys, time
sys.path.append('/opt/resolve/Developer/Scripting/Modules')
import DaVinciResolveScript as dvr
r = dvr.scriptapp('Resolve'); p = r.GetProjectManager().GetCurrentProject(); tl = p.GetCurrentTimeline()
print('page', r.GetCurrentPage())
tc0 = tl.GetCurrentTimecode()
fps = float(tl.GetSetting('timelineFrameRate'))
def tc(f):
    n = int(round(fps)); s = f // n
    return '%02d:%02d:%02d:%02d' % (s//3600, (s//60)%60, s%60, f % n)
print('fps', fps, 'cur', tc0)
f = int(sys.argv[2]); pg = r.GetCurrentPage(); r.OpenPage('color'); time.sleep(2)
print('set', tl.SetCurrentTimecode(tc(f)), tl.GetCurrentTimecode())
time.sleep(2)
print('export', p.ExportCurrentFrameAsStill(sys.argv[1]))
tl.SetCurrentTimecode(tc0); r.OpenPage(pg)
