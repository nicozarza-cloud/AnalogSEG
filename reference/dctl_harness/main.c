#include "gen.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int TW=320; float TRANSITION_PROGRESS=0;
static float A0[4][320*180],B0[4][320*180];
int main(int argc,char**argv){
  int Wd=320,Ht=180;
  for(int y=0;y<Ht;y++)for(int x=0;x<Wd;x++){int i=y*Wd+x;
    int ch=((x/20)+(y/20))&1; float g=(float)y/Ht;
    A0[0][i]=0.15f+0.35f*ch;A0[1][i]=0.25f+0.3f*ch+0.2f*g;A0[2][i]=0.75f;A0[3][i]=1;
    float r=hypotf(x-200,y-80)/120; B0[0][i]=0.95f*x/Wd;B0[1][i]=0.55f-0.3f*r;B0[2][i]=0.25f*y/Ht+0.1f*(r<0.4);B0[3][i]=1;}
  for(int k=1;k<argc;k++){char*e=strchr(argv[k],'=');*e=0;char*v=e+1;
#define F(n) if(!strcmp(argv[k],#n)) n=atof(v);
#define I(n) if(!strcmp(argv[k],#n)) n=atoi(v);
    I(mode)I(pattern)I(reverse)I(sdRaster)I(repeats)F(soft)F(borderW)F(modAmp)F(modFreq)F(rotation)F(fieldOff)F(fxAmount)F(fxCycles)F(logoScale)F(posX)F(posY)F(aspect)
    if(!strcmp(argv[k],"p"))TRANSITION_PROGRESS=atof(v);}
  printf("P6 %d %d 255\n",Wd,Ht);
  for(int y=0;y<Ht;y++)for(int x=0;x<Wd;x++){
    float4 o=transition(Wd,Ht,x,y,A0[0],A0[1],A0[2],A0[3],B0[0],B0[1],B0[2],B0[3]);
    float c[3]={o.x,o.y,o.z};for(int k=0;k<3;k++){float q=c[k]<0?0:c[k]>1?1:c[k];putchar((int)(q*255+.5));}}
  return 0;}
