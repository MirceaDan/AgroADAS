for epoch in range(EPOCHS):
    model.train()
    for images,
        masks,
        waypoints in loader:
        images=images.to(device)
        masks=masks.to(device)
        waypoints=waypoints.to(device)
        pred_mask,pred_wp=model(images)
        loss=criterion(
            pred_mask,
            masks,
            pred_wp,
            waypoints
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()