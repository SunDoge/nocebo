fn reduction()->vec2u{
    switch cfg.tags.x{
        case 4u,7u:{return vec2u(2,1);}
        case 5u,8u:{return vec2u(1);}
        default:{return vec2u(2);}
    }
}
fn depth_scale()->f32{
    let id=cfg.tags.x;
    return select(1.0,4.0,id==3u || (id>=6u && id<=8u));
}
