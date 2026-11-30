import re,sys
src=open(sys.argv[1]).read()
out=['#include "stub.h"']
for line in src.splitlines():
    m=re.match(r'DEFINE_UI_PARAMS\((\w+),[^,]*,\s*(\w+),\s*(.*)\)\s*$',line)
    if not m: out.append(line); continue
    name,kind,rest=m.groups()
    if kind=='DCTLUI_COMBO_BOX':
        d=rest.split(',')[0]; en=re.search(r'\{([^}]*)\}',rest).group(1)
        out.append(f'enum {{ {en} }}; int {name} = {d};')
    elif kind=='DCTLUI_CHECK_BOX' or kind=='DCTLUI_SLIDER_INT':
        out.append(f'int {name} = {rest.split(",")[0]};')
    elif kind=='DCTLUI_COLOR_PICKER':
        r,g,b=[x.strip() for x in rest.split(',')]
        out.append(f'float3 {name} = {{{r}f,{g}f,{b}f}};')
    else:
        out.append(f'float {name} = {rest.split(",")[0]}f;')
open(sys.argv[2],'w').write('\n'.join(out))
