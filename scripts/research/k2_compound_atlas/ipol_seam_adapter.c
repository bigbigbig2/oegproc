/* I/O wrapper for Raad & Galerne 2017 IPOL Image Quilting original boundary-cut. No path optimization reimplementation. Original AGPL source stays isolated in artifacts. */
#include <stdlib.h>
#include <assert.h>
#include <stddef.h>
#include "boundary_cut.h"
#include "random_number.h"
/* Exact initialize_image body from upstream common.c; no FFT or unused image I/O. */
void initialize_image(Image *im, int rows, int cols, int channels) {
    int size; im->h=rows; im->w=cols; im->c=channels;
    size=rows*cols*channels; im->img=(float *) calloc(size,sizeof(float));
}
__declspec(dllexport) int overlap_seam(const float *old_aligned,const float *new_patch,unsigned char *mask,int ps,int os,int axis,long seed) {
    Image oldimg,newimg,E,paths,boundary;Corner zero={0,0};int i;
    if(ps<2 || ps>160 || os<2 || os>=ps || (axis!=0 && axis!=1))return -1;
    oldimg.img=(float*)old_aligned; oldimg.h=ps; oldimg.w=ps; oldimg.c=3;
    newimg.img=(float*)new_patch; newimg.h=ps; newimg.w=ps; newimg.c=3;
    initialize_image(&boundary,ps,ps,1);
    random_number(&seed); /* deterministic tie seed, both upstream RNG states reset by one-line port */
    if(axis==0){
        initialize_image(&E,ps,os,1); initialize_image(&paths,ps-1,os,1);
        cumulative_vertical_error(&oldimg,newimg,&E,&paths,ps,os,0,0,zero);
        create_vertical_mask(&E,ps,os,&boundary,paths);
    }else{
        initialize_image(&E,os,ps,1); initialize_image(&paths,os,ps-1,1);
        cumulative_horizontal_error(&oldimg,newimg,&E,&paths,ps,os,0,0,zero);
        create_horizontal_mask(&E,ps,os,&boundary,paths);
    }
    for(i=0;i<ps*ps;i++)mask[i]=boundary.img[i]>0.5f?1:0;
    free(E.img);free(paths.img);free(boundary.img);return 0;
}