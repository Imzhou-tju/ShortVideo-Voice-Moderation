def plot_tsne(model, test_data, data_holder, filepath, NUM_CLASSES=20, experiment_name="experiment_0"):
    """
    !!!
    Part of code is taken from here:
    https://github.com/ZainNasrullah/music-artist-classification-crnn/blob/master/representation.py
    !!!

    plot scatter plot of test_data via t-SNE of inner model's representation. Use input of last FC layer

    params:
    model -- trained model
    test_data -- input data
    data_holder -- for get encoding-decoding for songs and artists
    out_path -- path for save image
    """
    model.eval()
    cudnn.benchmark = False
    dev = torch.device("cuda")
    model.to(dev)

    true_song_names = test_data[2]
    true_song_author_names = [data_holder.songs_artists[x] for x in true_song_names]

    dataset, loader = make_dataset_and_loader(test_data[:2], shuffle=False, batch_size=32)

    X_repr = []
    with torch.no_grad():
        for batch in tqdm(loader):
            X_repr.append(model.get_representation(batch[0].to(dev)).cpu())
            torch.cuda.empty_cache()
    X_repr = np.vstack(X_repr)

    tsne_model = TSNE()
    X_2d = tsne_model.fit_transform(X_repr)

    sns.set(font_scale=1.5)
    sns.set_palette("Paired", n_colors=NUM_CLASSES)
    plt.figure(figsize=(20, 20))
    # 使用 'husl' 色彩空间生成20种颜色
    palette = sns.color_palette("husl", NUM_CLASSES)
    sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1],
                    hue=true_song_author_names, palette=palette, s=50)
    plt.savefig(f"/data/xxyy/ada-sid/exps/artist20/baseline/crnn/"+filepath+"/tsne_{experiment_name}.png")
    plt.show()
    sns.set()