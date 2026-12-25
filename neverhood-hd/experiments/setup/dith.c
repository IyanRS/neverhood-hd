#include <string.h>
#include <stdlib.h>
static int nr(const float*c,const unsigned char*p,int n,const int*w){int b=0;float bd=1e30f;for(int i=0;i<n;i++){float a=c[0]-p[i*3],g=c[1]-p[i*3+1],d=c[2]-p[i*3+2],e=w[0]*a*a+w[1]*g*g+w[2]*d*d;if(e<bd){bd=e;b=i;}}return b;}
__declspec(dllexport) void ed(const float*in,int W,int H,const unsigned char*p,int n,float amt,int serp,unsigned char*out){float*f=malloc(W*H*12);memcpy(f,in,W*H*12);int w[3]={1,1,1};
for(int y=0;y<H;y++){int r=serp&&(y&1);for(int k=0;k<W;k++){int x=r?W-1-k:k,s=r?-1:1;float*c=f+(y*W+x)*3;int i=nr(c,p,n,w);out[y*W+x]=i;for(int q=0;q<3;q++){float e=(c[q]-p[i*3+q])*amt;
#define A(dx,dy,v) {int X=x+(dx)*s,Y=y+dy;if(X>=0&&X<W&&Y<H)f[(Y*W+X)*3+q]+=e*v/16;}
A(1,0,7)A(-1,1,3)A(0,1,5)A(1,1,1)}}}free(f);}
__declspec(dllexport) void ord(const float*in,int W,int H,const unsigned char*p,int n,float amt,unsigned char*out){static const int B[4][4]={{0,8,2,10},{12,4,14,6},{3,11,1,9},{15,7,13,5}};int w[3]={1,1,1};for(int y=0;y<H;y++)for(int x=0;x<W;x++){float c[3];for(int q=0;q<3;q++)c[q]=in[(y*W+x)*3+q]+amt*((B[y&3][x&3]+.5f)/16-.5f);out[y*W+x]=nr(c,p,n,w);}}
