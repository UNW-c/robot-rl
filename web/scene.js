import * as T from 'three';
import {OrbitControls} from '/controls.js';

export class RobotScene {
  constructor(canvas, binary) {
    this.canvas = canvas;
    this.scene = new T.Scene();
    this.scene.background = new T.Color(0xeff3f6);
    this.renderer = new T.WebGLRenderer({canvas, antialias:true, preserveDrawingBuffer:true});
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFSoftShadowMap;
    this.camera = new T.OrthographicCamera(-1,1,1,-1,0.01,8);
    this.camera.up.set(0,0,1);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls,{minZoom:0.45,maxZoom:6,maxPolarAngle:Math.PI*0.49});
    this.controls.addEventListener('change',()=>this.draw());
    this.scene.add(new T.HemisphereLight(0xffffff,0xc3d4df,1.9));
    const key = new T.DirectionalLight(0xfff5e6,2.5);
    key.position.set(-0.55,-0.8,1.5);
    key.castShadow = true;
    Object.assign(key.shadow.camera,{left:-0.8,right:0.8,top:0.8,bottom:-0.8,near:0.1,far:4});
    key.shadow.mapSize.set(1024,1024);
    key.shadow.bias = -0.0004;
    this.scene.add(key);
    const fill = new T.DirectionalLight(0xdaf4ff,1.1);
    fill.position.set(0.1,0.8,0.4);
    this.scene.add(fill);
    const ground = new T.Mesh(new T.PlaneGeometry(6,6),new T.ShadowMaterial({opacity:0.19}));
    ground.receiveShadow=true;
    ground.position.z=-0.0004;
    this.grid = new T.GridHelper(4,80,0x93a4b0,0xcbd6de);
    this.grid.rotation.x=Math.PI/2;
    this.grid.material.transparent=true;
    this.grid.material.opacity=0.65;
    this.scene.add(ground,this.grid);
    this.scene.fog=new T.Fog(0xeff3f6,1.55,2.48);
    this.parts=[];
    let offset=0;
    for (const color of [0x2a566e,0xf27831,0x129f89]) {
      const [vertices,faces]=new Uint32Array(binary,offset,2);
      offset+=8;
      const g=new T.BufferGeometry();
      g.setAttribute('position',new T.BufferAttribute(new Float32Array(binary,offset,vertices*3),3));
      offset+=vertices*12;
      g.setIndex(new T.BufferAttribute(new Uint32Array(binary,offset,faces*3),1));
      offset+=faces*12;
      const part=new T.Mesh(g,new T.MeshStandardMaterial({color,flatShading:true,metalness:0.24,roughness:0.46,side:T.DoubleSide}));
      part.castShadow=part.receiveShadow=true;
      part.matrixAutoUpdate=false;
      this.parts.push(part);
      this.scene.add(part);
    }
    this.hits=new T.Group();
    this.path=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x009078}));
    this.path.visible=false;
    this.scene.add(this.hits,this.path);
    this.home();
    new ResizeObserver(()=>this.resize()).observe(canvas);
    this.resize();
  }

  home() {
    this.controls.target.copy(this.center || new T.Vector3());
    this.camera.position.set(1.38,0.93,0.615).add(this.controls.target);
    this.camera.zoom=1;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.draw();
  }

  resize() {
    const w=this.canvas.clientWidth,h=this.canvas.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w,h,false);
    const half=Math.max(0.218,0.255*h/w);
    Object.assign(this.camera,{left:-half*w/h,right:half*w/h,top:half,bottom:-half});
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  trajectory(frames) {
    const bounds=new T.Box3();
    for(const frame of frames) {
      for(const part of frame.mesh) bounds.expandByPoint(new T.Vector3(...part.slice(0,3)));
      bounds.expandByPoint(new T.Vector3(...frame.tip));
    }
    this.center=bounds.getCenter(new T.Vector3());
    this.home();
    this.path.geometry.dispose();
    this.path.geometry=new T.BufferGeometry().setFromPoints(frames.map(f=>new T.Vector3(...f.tip)));
  }

  show(frame) {
    frame.mesh.forEach(([x,y,z,a,b,c,d,e,f,g,h,i],index)=>{
      const part=this.parts[index];
      part.matrix.set(a,b,c,x,d,e,f,y,g,h,i,z,0,0,0,1);
      part.matrixWorldNeedsUpdate=true;
    });
    while(this.hits.children.length<frame.hits.length) {
      const dot=new T.Mesh(new T.SphereGeometry(0.0036,12,8),
        new T.MeshBasicMaterial({color:0xf04438,depthTest:false}));
      dot.renderOrder=2;
      this.hits.add(dot);
    }
    this.hits.children.forEach((dot,i)=>{
      const hit=frame.hits[i];
      dot.visible=!!hit;
      if(hit) dot.position.set(hit[1],hit[2],hit[3]);
    });
    this.draw();
  }

  draw() { this.renderer.render(this.scene,this.camera); }
}
